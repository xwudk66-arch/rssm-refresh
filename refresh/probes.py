"""Paired simulator rollouts and open-loop reward diagnostics."""
import numpy as np
import torch

from dreamer.utils.utils import combine_det_and_stoch
from .grid import LIMIT, N_ACT, make_env, shortest_plan, start, split_catalog, level_panel
from .settings import DEPTHS, seed_for


def sample_actions(probs, uniforms):
    cut = np.cumsum(probs.detach().cpu().numpy(), axis=1)
    return np.minimum((uniforms[:, None] > cut).sum(axis=1), N_ACT - 1)


@torch.no_grad()
def online_episodes(agent, task, steps, seed):
    rng = np.random.default_rng(seed)
    n = agent.cfg.workers
    if steps % n:
        raise ValueError("Collection steps must divide across workers.")
    envs = [make_env(task) for _ in range(n)]
    levels = split_catalog(task)["train"]
    current = [start(env, rng.choice(levels)) for env in envs]
    episodes = []
    first = np.ones(n, dtype=bool)
    prev = np.zeros(n, dtype=int)
    state = agent.world._rssm._get_initial_state(n)
    for _ in range(steps // n):
        state = agent.observe(np.stack([ep.images[-1] for ep in current]), prev, state, first)
        prev = sample_actions(agent.action_probs(state), rng.random(n))
        first.fill(False)
        for i, (ep, env) in enumerate(zip(current, envs)):
            if ep.step(env, prev[i]):
                episodes.append(ep)
                current[i] = start(env, rng.choice(levels))
                first[i] = True
    episodes.extend(ep for ep in current if ep.actions)
    for env in envs:
        env.close()
    return episodes


@torch.no_grad()
def evaluate(agent, task, split, n, *, levels=None, noise_key="action-noise"):
    """A fixed uniform draw for each (test episode, time) pairs divergent trajectories."""
    levels = level_panel(task, split, n) if levels is None else list(levels)
    if len(levels) != n:
        raise ValueError("Expected one level per episode")
    rng = np.random.default_rng(seed_for(task, split, noise_key))
    uniforms = rng.random((LIMIT, n))
    envs = [make_env(task) for _ in levels]
    current = [start(env, s) for env, s in zip(envs, levels)]
    stats = [dict(level=s, reward=0., key=False, door=False, success=False, actions=[])
             for s in levels]
    active = np.ones(n, dtype=bool)
    prev = np.zeros(n, dtype=int)
    state = agent.world._rssm._get_initial_state(n)
    for t in range(LIMIT):
        state = agent.observe(np.stack([ep.images[-1] for ep in current]), prev, state, np.full(n, t == 0))
        prev = sample_actions(agent.action_probs(state), uniforms[t])
        for i in np.flatnonzero(active):
            env, ep, row = envs[i], current[i], stats[i]
            game = env.unwrapped
            ahead = game.grid.get(*game.front_pos)
            door_opened = (prev[i] == 5 and ahead is not None and ahead.type == "door"
                           and not ahead.is_open)
            done = ep.step(env, prev[i])
            row["actions"].append(int(prev[i]))
            row["reward"] += ep.rewards[-1]
            row["key"] |= game.carrying is not None and game.carrying.type == "key"
            row["door"] |= bool(door_opened and ahead.is_open)
            row["success"] |= ep.rewards[-1] > 0.
            active[i] = not done
        if not active.any():
            break
    for env in envs:
        env.close()
    return stats


def make_bank(task, split, n):
    """One reward and one zero endpoint per trajectory, both observable at every depth."""
    env = make_env(task)
    bank = []
    for i, level in enumerate(level_panel(task, split, n)):
        rng = np.random.default_rng(seed_for(task, split, "probe", i))
        ep = start(env, level)
        for _ in range(16 + int(rng.integers(4))):
            ep.step(env, int(rng.integers(2)))  # turns keep the start configuration solvable
        for action in shortest_plan(env):
            if ep.step(env, action):
                break
        if max(ep.rewards) <= 0:
            raise ValueError("Diagnostic collector did not reach the goal")
        end = len(ep.actions)
        zero = int(rng.integers(max(DEPTHS), end))
        bank.append((ep, (zero, end)))
    env.close()
    return bank


@torch.no_grad()
def probe(agent, bank):
    """Condition on the true prefix, then unroll the logged actions without future pixels."""
    samples = [(ep, end) for ep, ends in bank for end in ends]
    n = len(samples)
    state = agent.world._rssm._get_initial_state(n)
    max_t = max(end for _, end in samples)
    history_d, history_z = [], []
    for t in range(max_t):
        idx = [min(t, end - 1) for _, end in samples]
        images = np.stack([ep.images[j] for (ep, _), j in zip(samples, idx)])
        prev = [ep.actions[j - 1] if j else 0 for (ep, _), j in zip(samples, idx)]
        state = agent.observe(images, prev, state, np.full(n, t == 0))
        history_d.append(state[0])
        history_z.append(state[1])
    ds, zs = torch.stack(history_d), torch.stack(history_z)
    row = torch.arange(n, device=agent.device)
    predicted = {}
    for depth in DEPTHS:
        times = torch.tensor([end - depth for _, end in samples], device=agent.device)
        state = ds[times, row], zs[times, row]
        if depth == 1:
            probs = agent.action_probs(state).cpu().numpy()
        for k in range(depth):
            actions = [ep.actions[end - depth + k] for ep, end in samples]
            state = agent.prior_mode(actions, state)
        predicted[str(depth)] = agent.world.predict_reward(combine_det_and_stoch(*state)).flatten().tolist()
    actual = [ep.rewards[end - 1] for ep, end in samples]
    return {"actual": actual, "predicted": predicted}, probs


def policy_js(old, new):
    mid = (old + new) / 2
    return float((.5 * (old * (np.log(old) - np.log(mid))
                       + new * (np.log(new) - np.log(mid))).sum(axis=1)).mean())

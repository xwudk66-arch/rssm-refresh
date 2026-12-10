"""MiniGrid observations, configuration splits and scripted coverage."""
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym
import minigrid  # registers the tasks
from minigrid.wrappers import RGBImgPartialObsWrapper
import numpy as np

from .settings import TASKS, seed_for

RES = 32
LIMIT = 64
N_ACT = 7
AXES = ((1, 0), (0, 1), (-1, 0), (0, -1))
PIXELS = np.floor((np.arange(RES) + 0.5) * 28 / RES).astype(int)


def make_env(task):
    base = gym.make(TASKS[task], max_steps=LIMIT)
    return RGBImgPartialObsWrapper(base, tile_size=4)


def pixels(obs):
    return obs["image"][PIXELS[:, None], PIXELS]


def configuration(env):
    game = env.unwrapped
    data = game.grid.encode().tobytes() + bytes([*game.agent_pos, game.agent_dir])
    return sha256(data).hexdigest()


@lru_cache(maxsize=2)
def split_catalog(task):
    """Deduplicate initial configurations before assigning episodes to splits."""
    env = gym.make(TASKS[task], max_steps=LIMIT)
    unique = {}
    for reset in range(1024):
        env.reset(seed=reset)
        unique.setdefault(configuration(env), reset)
    env.close()
    ordered = sorted(unique.items())
    n_train, n_dev = int(.70 * len(ordered)), int(.15 * len(ordered))
    parts = (ordered[:n_train], ordered[n_train:n_train + n_dev], ordered[n_train + n_dev:])
    return {name: [s for _, s in rows] for name, rows in zip(("train", "dev", "test"), parts)}


def level_panel(task, split, size):
    pool = np.array(split_catalog(task)[split])
    rng = np.random.default_rng(seed_for(task, split, "panel"))
    return [int(s) for s in np.tile(rng.permutation(pool), (size + len(pool) - 1) // len(pool))[:size]]


def shortest_plan(env):
    """BFS in pose, key possession and door state. Only the collector uses this."""
    game = env.unwrapped
    grid = game.grid
    objects = {}
    walls = set()
    for x in range(grid.width):
        for y in range(grid.height):
            obj = grid.get(x, y)
            if obj:
                if obj.type == "wall":
                    walls.add((x, y))
                else:
                    objects[obj.type] = (x, y)
    door = objects.get("door")
    key = objects.get("key")
    unlocked = bool(door and grid.get(*door).is_open)
    start = (*map(int, game.agent_pos), int(game.agent_dir), game.carrying is not None, unlocked)
    queue = deque([start])
    parent = {start: None}
    while queue:
        state = queue.popleft()
        x, y, d, carrying, opened = state
        if (x, y) == objects["goal"]:
            path = []
            while parent[state] is not None:
                state, act = parent[state]
                path.append(act)
            return path[::-1]
        dx, dy = AXES[d]
        ahead = (x + dx, y + dy)
        neighbors = [(0, (x, y, (d-1) % 4, carrying, opened)),
                     (1, (x, y, (d+1) % 4, carrying, opened))]
        if ahead not in walls and (ahead != door or opened) and (ahead != key or carrying):
            neighbors.append((2, (*ahead, d, carrying, opened)))
        if ahead == key and not carrying:
            neighbors.append((3, (x, y, d, True, opened)))
        if ahead == door and carrying and not opened:
            neighbors.append((5, (x, y, d, carrying, True)))
        for act, nxt in neighbors:
            if nxt not in parent:
                parent[nxt] = (state, act)
                queue.append(nxt)
    raise ValueError("No solution from this collector state")


@dataclass
class Episode:
    reset: int
    images: list
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    dones: list = field(default_factory=list)

    def step(self, env, action):
        obs, reward, term, trunc, _ = env.step(int(action))
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.dones.append(bool(term or trunc))
        self.images.append(pixels(obs))
        return self.dones[-1]


def start(env, reset):
    obs, _ = env.reset(seed=int(reset))
    return Episode(int(reset), [pixels(obs)])


def collect_script(task, split, steps, seed, mode):
    rng = np.random.default_rng(seed)
    env = make_env(task)
    levels = split_catalog(task)[split]
    collected, episodes = 0, []
    while collected < steps:
        ep = start(env, rng.choice(levels))
        episodes.append(ep)
        plan = []
        while collected < steps:
            if mode == "random" or (mode == "perturbed" and rng.random() < .2):
                act = int(rng.integers(N_ACT))
                plan = []
            else:
                if not plan:
                    plan = shortest_plan(env)
                act = plan.pop(0)
            collected += 1
            if ep.step(env, act):
                break
    env.close()
    return episodes

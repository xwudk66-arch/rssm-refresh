"""Run or resume one warm-up or one branch. The launcher owns the wall clock."""
import argparse
import copy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from .agent import Agent
from .grid import collect_script, split_catalog
from .probes import evaluate, make_bank, online_episodes, policy_js, probe
from .replay import Replay
from .settings import ARMS, TASKS, schedule, seed_for, signature, write_json


def digest(path):
    with open(path, "rb") as f:
        return sha256(f.read()).hexdigest()


def revision():
    if os.environ.get("RSSM_COMMIT"):
        return os.environ["RSSM_COMMIT"]
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    return result.stdout.strip() or "working-tree"


def timed(times, name, function, *args):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    result = function(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times[name] = time.perf_counter() - start_time
    return result


def seed_phase(seed, *args):
    value = seed_for(seed, *args)
    torch.manual_seed(value)
    return np.random.default_rng(value)


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def restore(agent, folder):
    state = torch.load(folder / "weights.pt", map_location=agent.device, weights_only=True)
    agent.load(state)


def warmup(agent, task, seed, split, folder):
    cfg = agent.cfg
    times = {}
    parts = []
    for index, (source, count) in enumerate((("expert", cfg.replay_steps // 2),
                                              ("perturbed", cfg.replay_steps // 4),
                                              ("random", cfg.replay_steps // 4))):
        episodes = timed(times, source, collect_script, task, "train", count,
                         seed_for(task, seed, "warm", index), source)
        parts.append(Replay.from_episodes(episodes))
    merged = Replay.join(parts)
    merged.save(folder / "replay.npz")
    wm = timed(times, "warm_model", agent.update_world, [merged],
               seed_phase(seed, "warm_model"), cfg.warm_model)
    bc = timed(times, "warm_bc", agent.update_policy, [parts[0]],
               seed_phase(seed, "bc"), cfg.warm_bc, True)
    ac = timed(times, "warm_policy", agent.update_policy, [merged],
               seed_phase(seed, "warm_policy"), cfg.warm_policy)
    # The budget decision uses timings from development-only pilot jobs.
    bank = timed(times, "bank", make_bank, task, split, cfg.episodes)
    samples = [{"reset": ep.reset, "actions": ep.actions, "endpoints": ends} for ep, ends in bank]
    write_json(folder / "design.json", {"levels": split_catalog(task), "probe_bank": samples})
    save_state(folder / "weights.pt", agent.state())
    return {"timing": times, "loss": {"world": wm, "bc": bc, "imagination": ac},
            "train_actions": cfg.replay_steps, "source_successes": [int((p.arrays["reward"] > 0).sum())
                                                                    for p in parts],
            "split_counts": {name: len(levels) for name, levels in split_catalog(task).items()},
            "weight_sha256": digest(folder / "weights.pt"), "replay_sha256": digest(folder / "replay.npz")}


def run_cycle(agent, arm, task, seed, split, cycle, warm, history, bank, folder):
    cfg = agent.cfg
    times = {}
    eps = timed(times, "collect", online_episodes, agent, task, cfg.online_steps,
                seed_for(seed, task, cycle, "online"))
    latest = Replay.from_episodes(eps)
    latest.save(folder / "online.npz")
    history.append(latest)
    data = [warm, Replay.join(history)]
    cells = {}
    cells["old_old"] = timed(times, "old_old", evaluate, agent, task, split, cfg.episodes)
    old_probe, old_probs = timed(times, "old_probe", probe, agent, bank)
    old_world = copy.deepcopy(agent.world)
    wm_loss = timed(times, "refresh", agent.update_world, data,
                    seed_phase(seed, cycle, "world"), 0 if arm == "frozen" else cfg.refresh_steps)
    cells["new_old"] = timed(times, "new_old", evaluate, agent, task, split, cfg.episodes)
    new_probe, new_probs = timed(times, "new_probe", probe, agent, bank)
    ac_loss = timed(times, "policy", agent.update_policy, data,
                    seed_phase(seed, cycle, "policy"), cfg.policy_steps)
    cells["new_new"] = timed(times, "new_new", evaluate, agent, task, split, cfg.episodes)
    new_world = agent.world
    agent.world = old_world
    try:
        cells["old_new"] = timed(times, "old_new", evaluate, agent, task, split, cfg.episodes)
    finally:
        agent.world = new_world
    # These invariants exercise the actual deployment path with common random numbers.
    if arm in ("frozen", "heads"):
        if cells["old_old"] != cells["new_old"] or cells["old_new"] != cells["new_new"]:
            raise RuntimeError("A readout-only change altered the deployed actor")
        if not np.array_equal(old_probs, new_probs):
            raise RuntimeError("Mismatch on identical histories in a negative control")
    if arm == "frozen" and old_probe != new_probe:
        raise RuntimeError("Frozen reward predictions changed")
    save_state(folder / "weights.pt", agent.state())
    record = {"cycle": cycle, "train_actions": cfg.online_steps, "timing": times,
              "loss": {"world": wm_loss, "imagination": ac_loss}, "cells": cells,
              "probe_before": old_probe, "probe_after": new_probe, "policy_js": policy_js(old_probs, new_probs),
              "weight_sha256": digest(folder / "weights.pt"), "data_sha256": digest(folder / "online.npz")}
    write_json(folder / "metrics.json", record)
    return record


def worker(args):
    start_time = time.perf_counter()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.distributions.Distribution.set_default_validate_args(False)
    torch.backends.cudnn.benchmark = False
    # Deterministic kernels make the paired no-change controls exactly reproducible.
    torch.use_deterministic_algorithms(True)
    seed_phase(args.seed, args.task, "initialize")
    cfg = schedule(args.plan)
    split = "dev" if args.plan in ("profile", "smoke") else "test"
    task_dir = args.root / args.task / f"seed-{args.seed}"
    folder = task_dir / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    key = {"task": args.task, "seed": args.seed, "arm": args.arm, "plan": args.plan,
           "signature": signature(cfg), "commit": revision(), "split": split}
    manifest = folder / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if any(existing[k] != v for k, v in key.items()):
            raise ValueError(f"Incompatible existing job at {folder}")
        if (folder / "complete.json").exists():
            return
    else:
        write_json(manifest, {**key, "schedule": asdict(cfg), "python": platform.python_version(),
                              "torch": torch.__version__, "minigrid": version("minigrid"),
                              "numpy": np.__version__, "gymnasium": version("gymnasium"),
                              "cuda_runtime": torch.version.cuda,
                              "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"})
    agent = Agent(cfg, args.device)
    if args.arm == "warm":
        summary = warmup(agent, args.task, args.seed, split, folder)
    else:
        warm_dir = task_dir / "warm"
        warm_meta = json.loads((warm_dir / "manifest.json").read_text())
        if any(warm_meta[k] != key[k] for k in ("task", "seed", "plan", "signature", "commit", "split")):
            raise ValueError("Branch and warm-up have incompatible provenance")
        warm_record = json.loads((warm_dir / "complete.json").read_text())
        if digest(warm_dir / "weights.pt") != warm_record["weight_sha256"] or digest(warm_dir / "replay.npz") != warm_record["replay_sha256"]:
            raise ValueError("Warm-up artifact digest differs from the recorded digest")
        restore(agent, warm_dir)
        if args.arm == "heads":
            agent.restrict_to_heads()
        warm = Replay.load(warm_dir / "replay.npz")
        history = []
        bank = make_bank(args.task, split, cfg.episodes)
        cycle_digests = []
        for cycle in range(1, cfg.cycles + 1):
            cdir = folder / f"cycle-{cycle:02d}"
            cdir.mkdir(exist_ok=True)
            if (cdir / "metrics.json").exists():
                old_record = json.loads((cdir / "metrics.json").read_text())
                if digest(cdir / "weights.pt") != old_record["weight_sha256"] or digest(cdir / "online.npz") != old_record["data_sha256"]:
                    raise ValueError(f"Damaged checkpoint at {cdir}")
                restore(agent, cdir)
                history.append(Replay.load(cdir / "online.npz"))
            else:
                run_cycle(agent, args.arm, args.task, args.seed, split, cycle, warm, history, bank, cdir)
            cycle_digests.append(digest(cdir / "metrics.json"))
        summary = {"cycles": cfg.cycles, "cycle_digests": cycle_digests,
                   "warm_sha256": warm_record["weight_sha256"]}
    parameter_count = {"world": sum(p.numel() for p in agent.world.get_parameters()),
                       "actor_critic": sum(p.numel() for p in agent.behavior.get_parameters())}
    parameter_count["optimized_total"] = sum(parameter_count.values())
    write_json(folder / "complete.json", {**key, **summary, "parameter_count": parameter_count,
                                          "elapsed_seconds": time.perf_counter() - start_time,
                                          "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
                                          "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else 0})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--plan", choices=("full", "compact", "profile", "smoke"), required=True)
    parser.add_argument("--arm", choices=("warm", *ARMS), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    worker(parser.parse_args())


if __name__ == "__main__":
    main()

"""Post-study DoorKey check using a disjoint episode panel and a one-cycle replication."""
import argparse
import copy
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from .agent import Agent
from .grid import level_panel, split_catalog
from .probes import evaluate, make_bank, online_episodes, policy_js, probe
from .replay import Replay
from .run import digest, restore, seed_phase, warmup
from .settings import schedule, seed_for, write_json


def checked_restore(agent, folder, record, field="weight_sha256"):
    expected = record[field]
    if digest(folder / "weights.pt") != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {folder}")
    restore(agent, folder)
    return expected


def score(agent, levels, key):
    return evaluate(agent, "door", "test", len(levels), levels=levels, noise_key=key)


def reevaluate(agent, root, dest, levels, seed):
    warm = root / f"main/door/seed-{seed}/warm"
    full = warm.parent / "full"
    completion = json.loads((full / "complete.json").read_text())
    previous = warm
    previous_record = json.loads((warm / "complete.json").read_text())
    for i in range(1, 7):
        current = full / f"cycle-{i:02d}"
        metric_file = current / "metrics.json"
        if digest(metric_file) != completion["cycle_digests"][i - 1]:
            raise ValueError(f"Metrics SHA-256 mismatch: {metric_file}")
        record = json.loads(metric_file.read_text())
        old_hash = checked_restore(agent, previous, previous_record)
        old_world, old_behavior = copy.deepcopy((agent.world, agent.behavior))
        new_hash = checked_restore(agent, current, record)
        new_world, new_behavior = agent.world, agent.behavior
        cells = {}
        try:
            for key, world, actor in (
                ("old_old", old_world, old_behavior), ("new_old", new_world, old_behavior),
                ("old_new", old_world, new_behavior), ("new_new", new_world, new_behavior),
            ):
                agent.world, agent.behavior = world, actor
                cells[key] = score(agent, levels, "supplement-heldout-v1")
        finally:
            agent.world, agent.behavior = new_world, new_behavior
        write_json(dest / f"historical/seed-{seed}/cycle-{i:02d}.json",
                   {"seed": seed, "cycle": i, "old_sha256": old_hash, "new_sha256": new_hash,
                    "metric_sha256": digest(metric_file), "cells": cells})
        previous, previous_record = current, record


def replicate(agent, dest, levels, seed):
    folder = dest / f"corrected/seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    info = warmup(agent, "door", seed, "test", folder)
    warm = Replay.load(folder / "replay.npz")
    online = Replay.from_episodes(online_episodes(
        agent, "door", agent.cfg.online_steps, seed_for(seed, "door", 1, "online")))
    online.save(folder / "online.npz")
    data = [warm, online]
    bank = make_bank("door", "test", agent.cfg.episodes)
    cells = {}
    probe_old, probs_old = probe(agent, bank)
    panels = {"original": (level_panel("door", "test", 32), "action-noise"),
              "unused": (levels, "supplement-heldout-v1")}

    def evaluate_cell(name):
        cells[name] = {panel: score(agent, panel_levels, noise)
                       for panel, (panel_levels, noise) in panels.items()}

    evaluate_cell("old_old")
    # Separate actor updates use the same warm starts, data, update count and RNG seed.
    frozen = copy.deepcopy(agent)
    frozen.update_policy(data, seed_phase(seed, 1, "policy"), agent.cfg.policy_steps)
    agent.update_world(data, seed_phase(seed, 1, "world"), agent.cfg.refresh_steps)
    probe_new, probs_new = probe(agent, bank)
    evaluate_cell("new_old")
    agent.update_policy(data, seed_phase(seed, 1, "policy"), agent.cfg.policy_steps)
    evaluate_cell("new_new")
    new_world, new_behavior = agent.world, agent.behavior
    agent.world = frozen.world
    evaluate_cell("old_new")
    agent.behavior = frozen.behavior
    evaluate_cell("old_world_retrained")
    agent.world = new_world
    evaluate_cell("new_world_frozen_trained_actor")
    agent.behavior = new_behavior
    write_json(folder / "record.json", {
        "seed": seed, "warmup": info, "online_sha256": digest(folder / "online.npz"),
        "probe_before": probe_old, "probe_after": probe_new, "policy_js": policy_js(probs_old, probs_new),
        "cells": cells,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["historical", "corrected"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    start = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.distributions.Distribution.set_default_validate_args(False)
    seed_phase(args.seed, "door", "initialize")
    agent = Agent(schedule("full"), args.device)
    original = level_panel("door", "test", 32)
    levels = [level for level in split_catalog("door")["test"] if level not in original]
    if len(levels) != 44:
        raise ValueError("Unexpected DoorKey test split")
    if args.mode == "historical":
        reevaluate(agent, args.root, args.out, levels * 2, args.seed)
    else:
        replicate(agent, args.out, levels * 2, args.seed)
    write_json(args.out / f"{args.mode}/seed-{args.seed}/job.json",
               {"mode": args.mode, "seed": args.seed, "runtime_seconds": perf_counter() - start,
                "pytorch": torch.__version__, "device": torch.cuda.get_device_name()
                if args.device == "cuda" else args.device, "original_levels": original,
                "unused_levels": levels, "episodes_per_unused_config": 2,
                "code_sha256": {path: digest(Path(path)) for path in
                                ("refresh/review_experiment.py", "refresh/probes.py", "dreamer/behaviour.py")}})
    print(f"Completed {args.mode} seed {args.seed}", flush=True)


if __name__ == "__main__":
    main()

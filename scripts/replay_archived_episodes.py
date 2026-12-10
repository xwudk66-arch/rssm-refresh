"""Replay every archived crossover episode and audit the geometry of the test panels.

Run from the repository root:
    python -m scripts.replay_archived_episodes --root artifacts/2026-12-10_full
"""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from refresh.grid import level_panel, make_env, split_catalog
from refresh.settings import ARMS, TASKS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: {actual!r} != {expected!r}")


def split_geometry(env, splits, panel):
    def map_bytes(seed):
        env.reset(seed=seed)
        return env.grid.encode().tobytes()

    maps = {key: {map_bytes(seed) for seed in seeds} for key, seeds in splits.items()}
    return {
        "unique_grid_pose_heading_by_split": {key: len(s) for key, s in splits.items()},
        "unique_static_grids_by_split": {key: len(s) for key, s in maps.items()},
        "test_static_grids_seen_in_training": len(maps["train"] & maps["test"]),
        "panel_entries_on_training_static_grids": sum(map_bytes(s) in maps["train"] for s in panel),
        "panel_unique_configurations": len(set(panel)),
        "panel_configuration_frequencies": dict(sorted(Counter(panel).items())),
    }


def replay(env, level, actions):
    env.reset(seed=level)
    key = door = success = ended = False
    episode_return = 0.0
    for action in actions:
        if ended:
            raise ValueError(f"Action after terminal transition on level {level}")
        ahead = env.grid.get(*env.front_pos)
        toggled = action == 5 and ahead is not None and ahead.type == "door" and not ahead.is_open
        _, reward, terminal, truncated, _ = env.step(action)
        ended = terminal or truncated
        episode_return += reward
        success |= reward > 0.0
        key |= env.carrying is not None and env.carrying.type == "key"
        door |= bool(toggled and ahead.is_open)
    return success, episode_return, key, door, ended


def audit_task(root, task, expected_digests):
    panel = level_panel(task, "test", 32)
    splits = split_catalog(task)
    # Policies received pixels. Replaying stored actions only needs the underlying simulator.
    wrapped_env = make_env(task)
    env = wrapped_env.unwrapped

    @lru_cache(maxsize=None)
    def replay_once(level, actions):
        return replay(env, level, actions)

    episodes = cycles = 0
    try:
        geometry = split_geometry(env, splits, panel)
        for seed in range(3):
            seed_dir = root / "main" / task / f"seed-{seed}"
            require_equal(read(seed_dir / "warm/design.json")["levels"], splits, str(seed_dir))
            for arm in ARMS:
                for cycle in range(1, 7):
                    path = seed_dir / arm / f"cycle-{cycle:02d}" / "metrics.json"
                    raw = path.read_bytes()
                    label = path.relative_to(root).as_posix()
                    require_equal(hashlib.sha256(raw).hexdigest(), expected_digests[label], label)
                    cells = json.loads(raw)["cells"]
                    require_equal(set(cells), {"old_old", "new_old", "old_new", "new_new"}, label)
                    for name, trials in cells.items():
                        require_equal([row["level"] for row in trials], panel, label)
                        for i, row in enumerate(trials):
                            result = replay_once(row["level"], tuple(row["actions"]))
                            expected = (row["success"], row["reward"], row["key"], row["door"], True)
                            require_equal(result, expected, f"{label} {name} episode {i}")
                            episodes += 1
                    cycles += 1
        return {**geometry, "verified_cycle_files": cycles, "verified_episode_entries": episodes,
                "unique_reset_and_action_traces": replay_once.cache_info().currsize,
                "mismatches": 0}
    finally:
        wrapped_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    validation = read(args.root / "validation.json")
    results = {
        "training_source_commit": validation["source_commit"],
        "versions": {pkg: version(pkg) for pkg in ("minigrid", "gymnasium", "numpy", "pygame")},
        "checks": ["cycle metric SHA-256", "split catalog and panel sequence", "goal success",
                   "native return", "key pickup", "door opened", "episode ends on last action"],
        "tasks": {task: audit_task(args.root, task, validation["verified_metric_sha256"])
                  for task in TASKS},
    }
    output = args.root / "supplement" / "replay_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()


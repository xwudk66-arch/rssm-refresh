#!/usr/bin/env python3
"""Validate review follow-up panels, runtime consistency, and historical checkpoint links."""
import argparse
import hashlib
import json
from pathlib import Path

from refresh.grid import level_panel, make_env, split_catalog


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay_episode(env, episode):
    env.reset(seed=episode["level"])
    game = env.unwrapped
    success = key = door = False
    total_reward = 0.0
    ended = False
    for action in episode["actions"]:
        require(not ended, f"action follows terminal step on level {episode['level']}")
        ahead = game.grid.get(*game.front_pos)
        toggled = int(action) == 5 and ahead is not None and ahead.type == "door" and not ahead.is_open
        _, reward, terminal, truncated, _ = env.step(int(action))
        ended = terminal or truncated
        total_reward += reward
        success |= reward > 0.0
        key |= game.carrying is not None and game.carrying.type == "key"
        door |= bool(toggled and ahead.is_open)
    require(ended, f"episode does not end within stored action list: {episode['level']}")
    require(success == episode["success"], f"success mismatch on level {episode['level']}")
    require(abs(total_reward - episode["reward"]) < 1e-12, f"return mismatch on level {episode['level']}")
    require(key == episode["key"] and door == episode["door"],
            f"milestone mismatch on level {episode['level']}")


def validate(root, checkpoint_root):
    project = Path(__file__).resolve().parents[1]
    code_hashes = {name: digest(project / name) for name in
                   ("refresh/review_experiment.py", "refresh/probes.py", "dreamer/behaviour.py")}
    main_validation = read(checkpoint_root / "validation.json")
    require(main_validation["source_commit"] == "1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9",
            "historical checkpoint root is not the pinned training run")
    main_metric_hashes = main_validation["verified_metric_sha256"]
    runtime_versions = set()
    checked = {}
    replayed_episodes = 0
    env = make_env("door")
    original = level_panel("door", "test", 32)
    expected_unused = [level for level in split_catalog("door")["test"] if level not in original]
    require(len(expected_unused) == 44, "unexpected unused DoorKey test panel")
    recorded_unused = None
    runtime_file = (root / "runtime.txt").read_text(encoding="utf8").splitlines()
    runtime_values = dict(line.split("=", 1) for line in runtime_file if "=" in line)
    expected_seeds = {f"seed-{seed}" for seed in range(3)}
    for mode in ("historical", "corrected"):
        require({path.name for path in (root / mode).glob("seed-*") if path.is_dir()} == expected_seeds,
                f"{mode} output does not contain exactly three seed directories")
    for mode in ("historical", "corrected"):
        for seed in range(3):
            folder = root / mode / f"seed-{seed}"
            job = read(folder / "job.json")
            require(job["mode"] == mode and job["seed"] == seed, f"wrong job identity: {folder}")
            require(job["original_levels"] == original, f"original panel changed: {folder}")
            unused = job["unused_levels"]
            require(unused == expected_unused, f"unused panel does not match fixed test catalog: {folder}")
            if recorded_unused is None:
                recorded_unused = unused
            require(unused == recorded_unused, f"jobs use different unused panels: {folder}")
            require(not set(unused) & set(original), f"panels overlap: {folder}")
            require(job["episodes_per_unused_config"] == 2, f"draw count changed: {folder}")
            require(job["code_sha256"] == code_hashes, f"source digest mismatch: {folder}")
            require(job["pytorch"] == runtime_values.get("torch"),
                    f"job and root PyTorch versions differ: {folder}")
            require(runtime_values.get("gpu_count") == "2" and "RTX 4090" in job["device"],
                    f"unexpected follow-up hardware: {folder}")
            runtime_versions.add((job["pytorch"], job["device"]))
            expected_unused_episodes = unused * 2

            if mode == "historical":
                completion = read(checkpoint_root / "main/door" / f"seed-{seed}" / "full/complete.json")
                require(completion["cycles"] == 6, f"historical checkpoint count mismatch: seed {seed}")
                cycle_files = {path.name for path in folder.glob("cycle-*.json")}
                require(cycle_files == {f"cycle-{cycle:02d}.json" for cycle in range(1, 7)},
                        f"historical output has missing or extra cycles: {folder}")
                previous = read(checkpoint_root / "main/door" / f"seed-{seed}" / "warm/complete.json")["weight_sha256"]
                for cycle in range(1, 7):
                    output = read(folder / f"cycle-{cycle:02d}.json")
                    metric_path = checkpoint_root / "main/door" / f"seed-{seed}" / "full" / f"cycle-{cycle:02d}/metrics.json"
                    metric = read(metric_path)
                    rel_metric = metric_path.relative_to(checkpoint_root).as_posix()
                    manifest_digest = main_metric_hashes.get(rel_metric)
                    require(manifest_digest == completion["cycle_digests"][cycle - 1]
                            and digest(metric_path) == manifest_digest,
                            f"checkpoint metric digest mismatch: {metric_path}")
                    require(output["seed"] == seed and output["cycle"] == cycle,
                            f"cycle identity mismatch: {folder} cycle {cycle}")
                    require(output["old_sha256"] == previous, f"broken old-checkpoint link: {folder} cycle {cycle}")
                    require(output["new_sha256"] == metric["weight_sha256"], f"new-checkpoint link mismatch: {folder} cycle {cycle}")
                    require(output["metric_sha256"] == digest(metric_path), f"metric reference mismatch: {folder} cycle {cycle}")
                    require(set(output["cells"]) == {"old_old", "new_old", "old_new", "new_new"},
                            f"missing crossover cell: {folder} cycle {cycle}")
                    for cell, episodes in output["cells"].items():
                        require([ep["level"] for ep in episodes] == expected_unused_episodes,
                                f"unpaired historical episode panel: {folder} cycle {cycle} {cell}")
                        require(all(len(ep["actions"]) <= 64 for ep in episodes),
                                f"episode exceeds task cap: {folder} cycle {cycle} {cell}")
                        for ep in episodes:
                            replay_episode(env, ep)
                            replayed_episodes += 1
                    previous = output["new_sha256"]
                    checked[str((folder / f"cycle-{cycle:02d}.json").relative_to(root))] = digest(folder / f"cycle-{cycle:02d}.json")
            else:
                record = read(folder / "record.json")
                require(record["seed"] == seed, f"corrected seed mismatch: {folder}")
                require(set(record["cells"]) == {"old_old", "new_old", "new_new", "old_new",
                                                   "old_world_retrained", "new_world_frozen_trained_actor"},
                        f"corrected comparator cells missing: {folder}")
                require(digest(folder / "weights.pt") == record["warmup"]["weight_sha256"],
                        f"warm-up checkpoint digest mismatch: {folder}")
                require(digest(folder / "replay.npz") == record["warmup"]["replay_sha256"],
                        f"warm-up replay digest mismatch: {folder}")
                require(digest(folder / "online.npz") == record["online_sha256"],
                        f"online replay digest mismatch: {folder}")
                for cell, panels in record["cells"].items():
                    require(set(panels) == {"original", "unused"}, f"corrected panel missing: {folder} {cell}")
                    require([ep["level"] for ep in panels["original"]] == original,
                            f"unpaired original panel: {folder} {cell}")
                    require([ep["level"] for ep in panels["unused"]] == expected_unused_episodes,
                            f"unpaired unused panel: {folder} {cell}")
                    require(all(len(ep["actions"]) <= 64 for panel in panels.values() for ep in panel),
                            f"episode exceeds task cap: {folder} {cell}")
                    for panel in panels.values():
                        for ep in panel:
                            replay_episode(env, ep)
                            replayed_episodes += 1
                checked[str((folder / "record.json").relative_to(root))] = digest(folder / "record.json")

            checked[str((folder / "job.json").relative_to(root))] = digest(folder / "job.json")

    require(len(runtime_versions) == 1, f"review jobs mix runtimes or devices: {runtime_versions}")
    for name in ("seed_summary.csv", "group_summary.csv"):
        require((root / name).is_file(), f"summary missing: {name}")
        checked[name] = digest(root / name)
    env.close()
    output = {
        "status": "PASS",
        "runtime_device_pairs": sorted([list(x) for x in runtime_versions]),
        "historical_seeds": 3,
        "historical_cycles_verified": 18,
        "corrected_seeds": 3,
        "historical_source_commit": main_validation["source_commit"],
        "original_panel": {"slots": len(original), "unique_starts": len(set(original))},
        "unused_panel": {"configurations_per_seed": 44, "action_draws_per_configuration": 2,
                         "episodes_per_seed": 88},
        "checkpoint_root_checked": True,
        "simulator_replayed_episodes": replayed_episodes,
        "code_sha256": code_hashes,
        "verified_output_sha256": checked,
    }
    (root / "validation.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    print(f"Validated 18 historical cycles and 3 corrected seeds at {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    args = parser.parse_args()
    validate(args.root, args.checkpoint_root)

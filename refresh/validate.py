"""Audit completeness, provenance, digests, and paired held-out panels."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


TASKS = ("door", "empty")
SEEDS = (0, 1, 2)
ARMS = ("frozen", "heads", "full")
CYCLES = 6
SOURCE_COMMIT = "1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    decision = read(root / "decision.json")
    selected = decision["selected"]
    require(tuple(selected["tasks"]) == TASKS and selected["plan"] == "full",
            "The selected plan differs from the predeclared full two-task matrix")
    require(decision["commit"] == SOURCE_COMMIT, "Decision commit differs from pinned source")
    run_complete = read(root / "complete.json")
    require(tuple(run_complete["tasks"]) == TASKS and run_complete["plan"] == "full",
            "The launcher completion record does not cover the selected matrix")
    for name in ("hardware.csv", "pip-freeze.txt", "system.txt", "launcher.log"):
        require((root / name).is_file(), f"Missing run provenance file: {name}")

    branch_count, warm_count = 0, 0
    metric_hashes = {}
    panel_by_task = {}
    probe_targets_by_task_cycle = {}
    for task in TASKS:
        for seed in SEEDS:
            task_seed = root / "main" / task / f"seed-{seed}"
            warm = task_seed / "warm"
            warm_meta, warm_record = read(warm / "manifest.json"), read(warm / "complete.json")
            require(warm_meta["task"] == task and warm_meta["seed"] == seed
                    and warm_meta["arm"] == "warm" and warm_meta["plan"] == "full"
                    and warm_meta["commit"] == SOURCE_COMMIT and warm_meta["split"] == "test",
                    f"Warm provenance mismatch: {task} seed {seed}")
            require(digest(warm / "weights.pt") == warm_record["weight_sha256"],
                    f"Warm checkpoint digest mismatch: {task} seed {seed}")
            require(digest(warm / "replay.npz") == warm_record["replay_sha256"],
                    f"Warm replay digest mismatch: {task} seed {seed}")
            require((warm / "design.json").is_file(), f"Missing probe design: {task} seed {seed}")
            warm_count += 1

            for arm in ARMS:
                branch = task_seed / arm
                manifest, complete = read(branch / "manifest.json"), read(branch / "complete.json")
                require(manifest["task"] == task and manifest["seed"] == seed
                        and manifest["arm"] == arm and manifest["plan"] == "full"
                        and manifest["signature"] == warm_meta["signature"]
                        and manifest["commit"] == SOURCE_COMMIT and manifest["split"] == "test",
                        f"Branch provenance mismatch: {task} seed {seed} {arm}")
                require(complete["cycles"] == CYCLES and len(complete["cycle_digests"]) == CYCLES,
                        f"Incomplete cycle manifest: {task} seed {seed} {arm}")
                require(len(list(branch.glob("cycle-*/metrics.json"))) == CYCLES,
                        f"Unexpected cycle file count: {task} seed {seed} {arm}")
                require(complete["warm_sha256"] == warm_record["weight_sha256"],
                        f"Warm checkpoint link mismatch: {task} seed {seed} {arm}")
                branch_count += 1
                for cycle in range(1, CYCLES + 1):
                    folder = branch / f"cycle-{cycle:02d}"
                    metric_path = folder / "metrics.json"
                    record_hash = digest(metric_path)
                    require(record_hash == complete["cycle_digests"][cycle - 1],
                            f"Cycle record digest mismatch: {metric_path}")
                    record = read(metric_path)
                    require(record["cycle"] == cycle, f"Cycle index mismatch: {metric_path}")
                    require(digest(folder / "weights.pt") == record["weight_sha256"],
                            f"Checkpoint digest mismatch: {folder}")
                    require(digest(folder / "online.npz") == record["data_sha256"],
                            f"Online data digest mismatch: {folder}")
                    metric_hashes[str(metric_path.relative_to(root))] = record_hash

                    episodes = record["cells"]["old_old"]
                    levels = [int(ep["level"]) for ep in episodes]
                    require(len(levels) == 32, f"Expected 32 paired test episodes: {metric_path}")
                    for cell in record["cells"].values():
                        require([int(ep["level"]) for ep in cell] == levels,
                                f"Crossover cells do not share a panel: {metric_path}")
                    panel_key = (task, cycle)
                    if panel_key in panel_by_task:
                        require(panel_by_task[panel_key] == levels,
                                f"Arms use different held-out levels: {panel_key}")
                    else:
                        panel_by_task[panel_key] = levels
                    targets = record["probe_before"]["actual"]
                    require(len(targets) == 64 and sum(x <= 0 for x in targets) == 32
                            and sum(x > 0 for x in targets) == 32,
                            f"Probe targets are not 32/32 event-balanced: {metric_path}")
                    probe_key = (task, cycle)
                    if probe_key in probe_targets_by_task_cycle:
                        require(probe_targets_by_task_cycle[probe_key] == targets,
                                f"Arms use different probe targets: {probe_key}")
                    else:
                        probe_targets_by_task_cycle[probe_key] = targets
                    if arm in ("frozen", "heads"):
                        require(record["cells"]["old_old"] == record["cells"]["new_old"]
                                and record["cells"]["old_new"] == record["cells"]["new_new"],
                                f"Readout-only negative-control invariant failed: {metric_path}")
                    if arm == "heads":
                        require(record["policy_js"] == 0,
                                f"Head-only representation invariance failed: {metric_path}")
                    if arm == "frozen":
                        require(record["probe_before"] == record["probe_after"]
                                and record["policy_js"] == 0,
                                f"Frozen-model invariance failed: {metric_path}")

    require(warm_count == 6 and branch_count == 18,
            f"Expected 6 warm-ups and 18 branches, found {warm_count} and {branch_count}")
    controls = read(root / "controls.json")
    for task in TASKS:
        require(controls[task]["split"] == "test",
                f"Control panel metadata mismatch: {task}")
        require(controls[task]["levels"] == panel_by_task[(task, 1)],
                f"Control levels differ from the held-out panel: {task}")
        for name in ("random", "shortest_path"):
            require(controls[task][name]["n"] == 32
                    and [int(ep["level"]) for ep in controls[task]["episodes"][name]]
                    == controls[task]["levels"],
                    f"Control episodes do not match the 32-level panel: {task} {name}")

    summary = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": SOURCE_COMMIT,
        "selected_plan": "full",
        "tasks": list(TASKS),
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "completed_warmups": warm_count,
        "completed_branches": branch_count,
        "verified_cycle_records": len(metric_hashes),
        "verified_metric_sha256": metric_hashes,
        "checks": ["provenance", "warm and cycle artifact digests", "six-cycle completeness",
                   "paired 32-episode panel", "balanced 32/32 reward probes",
                   "frozen and head-only negative-control invariants", "held-out controls"],
    }
    out = root / "validation.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Validated {warm_count} warm-ups, {branch_count} branches, "
          f"{len(metric_hashes)} cycle records; wrote {out}")


if __name__ == "__main__":
    main()

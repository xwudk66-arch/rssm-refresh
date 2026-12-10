#!/usr/bin/env python3
"""Aggregate DoorKey review experiments with one row per training seed and panel."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

CONTRASTS = {
    "model_swap": ("new_old", "old_old"),
    "actor_update_on_refreshed_model": ("new_new", "new_old"),
    "refreshed_actor_swap_on_old_model": ("old_new", "old_old"),
    "joint_update": ("new_new", "old_old"),
    "actor_update_trained_on_old_model": ("old_world_retrained", "old_old"),
    "refreshed_vs_frozen_training_deployed_pairs": ("new_new", "old_world_retrained"),
    "training_model_choice_evaluated_on_refreshed_model": ("new_new", "new_world_frozen_trained_actor"),
    "training_model_choice_evaluated_on_old_model": ("old_new", "old_world_retrained"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def contrasts(cells, levels):
    if any([item["level"] for item in values] != levels for values in cells.values()):
        raise ValueError("Paired levels differ from the recorded panel")
    result = {}
    for cell, values in cells.items():
        result[f"success_{cell}"] = mean(int(row["success"]) for row in values)
        result[f"return_{cell}"] = mean(row["reward"] for row in values)
    for name, (a, b) in CONTRASTS.items():
        if a in cells and b in cells:
            result[f"success_{name}"] = result[f"success_{a}"] - result[f"success_{b}"]
            result[f"return_{name}"] = result[f"return_{a}"] - result[f"return_{b}"]
    return result


def probe_changes(record):
    out = {}
    for depth in ("1", "5", "15"):
        series = []
        for suffix in ("before", "after"):
            probe = record[f"probe_{suffix}"]
            splits = [
                [abs(target - pred) for target, pred in zip(probe["actual"], probe["predicted"][depth])
                 if (target > 0) == positive] for positive in (False, True)
            ]
            if [len(group) for group in splits] != [32, 32]:
                raise ValueError("Probe balance changed")
            series.append(mean(mean(group) for group in splits))
        out[f"balanced_mae_delta_{depth}"] = series[1] - series[0]
    out["policy_js"] = record["policy_js"]
    return out


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = []
    for mode in ("historical", "corrected"):
        for seed in range(3):
            folder = args.root / mode / f"seed-{seed}"
            job = load(folder / "job.json")
            unused = job["unused_levels"]
            original = job["original_levels"]
            if len(set(unused)) != 44 or len(set(original)) != 32 or set(unused) & set(original):
                raise ValueError("Invalid original and unused DoorKey panels")
            unused = unused * job["episodes_per_unused_config"]
            if mode == "historical":
                cycles = [load(folder / f"cycle-{i:02d}.json") for i in range(1, 7)]
                metrics = [contrasts(cycle["cells"], unused) for cycle in cycles]
                if any(c["new_sha256"] != d["old_sha256"] for c, d in zip(cycles, cycles[1:])):
                    raise ValueError("Noncontiguous historical checkpoint chain")
                rows.append(dict(mode=mode, panel="unused", seed=seed, cycles=6, episodes=len(unused),
                                 **{key: mean(row[key] for row in metrics) for key in metrics[0]}))
            else:
                record = load(folder / "record.json")
                for panel, levels in (("original", original), ("unused", unused)):
                    cells = {cell: panels[panel] for cell, panels in record["cells"].items()}
                    metrics = contrasts(cells, levels)
                    if panel == "original":
                        # The reward diagnostic uses the original fixed bank in both runs.
                        metrics.update(probe_changes(record))
                    rows.append(dict(mode=mode, panel=panel, seed=seed, cycles=1, episodes=len(levels), **metrics))
    write(args.root / "seed_summary.csv", rows)
    aggregates = []
    for mode, panel in sorted({(row["mode"], row["panel"]) for row in rows}):
        selected = [row for row in rows if row["mode"] == mode and row["panel"] == panel]
        for metric in selected[0]:
            if metric in ("mode", "panel", "seed", "cycles", "episodes"):
                continue
            sample = [row[metric] for row in selected]
            aggregates.append(dict(mode=mode, panel=panel, metric=metric, mean=mean(sample), sd=stdev(sample),
                                   seed0=sample[0], seed1=sample[1], seed2=sample[2]))
    write(args.root / "group_summary.csv", aggregates)
    print(f"Wrote {len(rows)} seed/panel rows and {len(aggregates)} aggregate rows")


if __name__ == "__main__":
    main()

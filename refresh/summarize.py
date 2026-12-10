"""Summarize cycle-level metrics within seeds before describing seed variation."""
import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics

from .analyze import enrich, load_rows
from .settings import ARMS, TASKS


FIELDS = (
    "initial_success", "final_success",
    "mean_S00_success", "mean_S10_success", "mean_S01_success", "mean_S11_success",
    "mean_S00_return", "mean_S10_return", "mean_S01_return", "mean_S11_return",
    "model_only_success_delta", "actor_gain_refreshed_model", "actor_gain_old_model",
    "actor_update_interaction",
    "joint_success_delta", "balanced_mae_delta_1", "balanced_mae_delta_5",
    "balanced_mae_delta_15", "policy_js",
)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def seed_level_rows(root):
    rows = enrich(load_rows(root))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["arm"], row["seed"])].append(row)
    output = []
    for (task, arm, seed), group in sorted(groups.items()):
        group.sort(key=lambda row: row["cycle"])
        initial = group[0]["cells"]["old_old"]["success_rate"]
        final = group[-1]["cells"]["new_new"]["success_rate"]
        item = {"task": task, "arm": arm, "seed": seed, "cycles": len(group),
                "initial_success": initial, "final_success": final}
        for cell in ("old_old", "new_old", "old_new", "new_new"):
            label = {"old_old": "S00", "new_old": "S10",
                     "old_new": "S01", "new_new": "S11"}[cell]
            item[f"mean_{label}_success"] = statistics.mean(
                row["cells"][cell]["success_rate"] for row in group)
            item[f"mean_{label}_return"] = statistics.mean(
                row["cells"][cell]["return_mean"] for row in group)
        item["model_only_success_delta"] = statistics.mean(
            row["cells"]["new_old"]["success_rate"] - row["cells"]["old_old"]["success_rate"]
            for row in group)
        item["actor_gain_refreshed_model"] = statistics.mean(
            row["cells"]["new_new"]["success_rate"] - row["cells"]["new_old"]["success_rate"]
            for row in group)
        item["actor_gain_old_model"] = statistics.mean(
            row["cells"]["old_new"]["success_rate"] - row["cells"]["old_old"]["success_rate"]
            for row in group)
        item["actor_update_interaction"] = statistics.mean(
            (row["cells"]["new_new"]["success_rate"] - row["cells"]["new_old"]["success_rate"])
            - (row["cells"]["old_new"]["success_rate"] - row["cells"]["old_old"]["success_rate"])
            for row in group)
        item["joint_success_delta"] = statistics.mean(
            row["cells"]["new_new"]["success_rate"] - row["cells"]["old_old"]["success_rate"]
            for row in group)
        for depth in (1, 5, 15):
            item[f"balanced_mae_delta_{depth}"] = statistics.mean(
                row["mae_after"][depth]["balanced"] - row["mae_before"][depth]["balanced"]
                for row in group)
        item["policy_js"] = statistics.mean(row["policy_js"] for row in group)
        output.append(item)
    return output


def group_rows(seed_rows):
    groups = defaultdict(list)
    for row in seed_rows:
        groups[(row["task"], row["arm"])].append(row)
    output = []
    for (task, arm), group in sorted(groups.items()):
        item = {"task": task, "arm": arm, "n_seeds": len(group)}
        for field in FIELDS:
            values = [float(row[field]) for row in group]
            item[f"{field}_mean"] = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            item[f"{field}_sd"] = sd
            item[f"{field}_sem"] = sd / math.sqrt(len(values)) if values else 0.0
        output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.root / "report"
    out.mkdir(parents=True, exist_ok=True)
    seed_rows = seed_level_rows(args.root)
    expected = {(task, arm, seed) for task in TASKS for arm in ARMS for seed in range(3)}
    observed = {(row["task"], row["arm"], row["seed"]) for row in seed_rows}
    if observed != expected or any(row["cycles"] != 6 for row in seed_rows):
        raise ValueError("Expected three seeds with six complete cycles for every task and arm")
    group_summary = group_rows(seed_rows)
    write_csv(out / "seed_level_summary.csv", seed_rows,
              ["task", "arm", "seed", "cycles", *FIELDS])
    group_fields = ["task", "arm", "n_seeds"] + [f"{field}_{stat}"
                    for field in FIELDS for stat in ("mean", "sd", "sem")]
    write_csv(out / "group_summary.csv", group_summary, group_fields)
    print(f"Summarized {len(seed_rows)} seed-level trajectories into "
          f"{out / 'seed_level_summary.csv'} and {out / 'group_summary.csv'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot seed-level effects from scripts/summarize_review_experiment.py outputs."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


LABELS = {
    "success_model_swap": "Model swap\nS10 − S00",
    "success_actor_update_on_refreshed_model": "Actor update\nS11 − S10",
    "success_training_model_choice_evaluated_on_refreshed_model": "Train on M1 vs M0\n(deploy M1)",
    "success_training_model_choice_evaluated_on_old_model": "Train on M1 vs M0\n(deploy M0)",
}
PANELS = (
    ("historical", "unused", ("success_model_swap", "success_actor_update_on_refreshed_model"),
     "Historical checkpoints\nadditional test configurations"),
    ("corrected", "original", ("success_model_swap",
     "success_training_model_choice_evaluated_on_refreshed_model",
     "success_training_model_choice_evaluated_on_old_model"), "Corrected matched replay\noriginal panel"),
    ("corrected", "unused", ("success_model_swap",
     "success_training_model_choice_evaluated_on_refreshed_model",
     "success_training_model_choice_evaluated_on_old_model"), "Corrected matched replay\nadditional test configurations"),
)


def load(path):
    with path.open(newline="", encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Follow-up output root")
    parser.add_argument("--out", type=Path, help="PNG output path")
    args = parser.parse_args()
    rows = load(args.root / "seed_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    seed_colors = ("#2878B5", "#E07B39", "#3A923A")
    handles = {}
    for ax, (mode, panel, metrics, title) in zip(axes, PANELS):
        selected = sorted((row for row in rows if row["mode"] == mode and row["panel"] == panel),
                          key=lambda row: int(row["seed"]))
        if len(selected) != 3:
            raise ValueError(f"Expected three seed rows for {mode}/{panel}, found {len(selected)}")
        positions = list(range(len(metrics)))
        for index, metric in enumerate(metrics):
            values = [float(row[metric]) * 100. for row in selected]
            center, spread = mean(values), stdev(values)
            ax.errorbar(index, center, yerr=spread, fmt="_", color="black", capsize=3,
                        linewidth=1.2, zorder=2)
            for seed, (value, color) in enumerate(zip(values, seed_colors)):
                handle = ax.scatter(index + (seed - 1) * 0.075, value, s=34, color=color,
                                    edgecolor="white", linewidth=0.35, zorder=3,
                                    label=f"Seed {seed}" if index == 0 else None)
                if index == 0:
                    handles[f"Seed {seed}"] = handle
        ax.axhline(0., color="0.45", linewidth=0.8, linestyle="--")
        ax.set_xticks(positions, [LABELS[metric] for metric in metrics], rotation=0, ha="center")
        ax.tick_params(axis="x", labelsize=8, pad=5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.2, linewidth=0.6)
        ax.margins(x=0.16)
    axes[0].set_ylabel("Success difference (percentage points)")
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output = args.out or (args.root / "figures" / "fig6_followup_sensitivity.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

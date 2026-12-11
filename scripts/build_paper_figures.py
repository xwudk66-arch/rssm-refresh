#!/usr/bin/env python3
"""Build publication-grade vector PDF and high-DPI PNG figures for the paper.

Reads exclusively from verified archived records in `artifacts/2026-12-10_full/`
and `artifacts/2026-12-10_review-v2/` without modifying any archived file.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from refresh.analyze import enrich, load_rows, mean_sem, primary_summary, replay_frames

HIST_ROOT = REPO_ROOT / "artifacts" / "2026-12-10_full"
FOLLOWUP_ROOT = REPO_ROOT / "artifacts" / "2026-12-10_review-v2" / "review-v2-torch213"
OUT_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe publication palette (Okabe-Ito inspired)
ARM_COLORS = {
    "full": "#0072B2",
    "heads": "#D55E00",
    "frozen": "#6C757D",
}
ARM_LABELS = {
    "full": "Full refresh",
    "heads": "Heads-only",
    "frozen": "Frozen",
}
ARM_MARKERS = {
    "full": "o",
    "heads": "s",
    "frozen": "^",
}
SEED_COLORS = ("#0072B2", "#D55E00", "#009E73")
TASK_TITLES = {
    "door": "DoorKey-6x6",
    "empty": "Empty-Random-6x6",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#CCCCCC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig1_learning_curves(rows: list[dict], controls: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, task in zip(axes, ("door", "empty")):
        for arm in ("full", "heads", "frozen"):
            series = defaultdict(list)
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            for seed in sorted({r["seed"] for r in group}):
                seq = sorted((r for r in group if r["seed"] == seed), key=lambda r: r["cycle"])
                xs = [0]
                ys = [seq[0]["cells"]["old_old"]["success_rate"] * 100.0]
                steps = 0
                for r in seq:
                    steps += r["steps"]
                    xs.append(steps)
                    ys.append(r["cells"]["new_new"]["success_rate"] * 100.0)
                for x, y in zip(xs, ys):
                    series[x].append(y)
            xvals = sorted(series)
            means, sems = zip(*(mean_sem(series[x]) for x in xvals))
            ax.errorbar(
                [x / 1000.0 for x in xvals],
                means,
                yerr=sems,
                marker=ARM_MARKERS[arm],
                markersize=4.5,
                capsize=2.5,
                elinewidth=1.0,
                linewidth=1.6,
                color=ARM_COLORS[arm],
                label=ARM_LABELS[arm],
            )
        oracle_val = controls[task]["shortest_path"]["success_rate"] * 100.0
        rand_val = controls[task]["random"]["success_rate"] * 100.0
        ax.axhline(oracle_val, linestyle="--", color="#333333", alpha=0.65, linewidth=1.0, label="Shortest-path oracle")
        ax.axhline(rand_val, linestyle=":", color="#555555", alpha=0.75, linewidth=1.1, label="Random policy")
        ax.set_title(TASK_TITLES[task], pad=6)
        ax.set_xlabel("Online environment steps (thousands)")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.set_ylim(-5, 108)
        ax.grid(True, axis="y")
    axes[0].set_ylabel("Held-out success rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.07), columnspacing=1.1, handletextpad=0.45)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_fig(fig, "fig1_learning_curves")


def build_fig2_prediction_error(rows: list[dict]) -> None:
    group = [r for r in rows if r["task"] == "door" and r["arm"] == "full"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharex=True)
    for ax, depth in zip(axes, (1, 5, 15)):
        for when, color, marker, offset, label in (
            ("mae_before", "#6C757D", "s", -0.10, "Before refresh ($M_0$)"),
            ("mae_after", "#0072B2", "o", 0.10, "After refresh ($M_1$)"),
        ):
            by_cycle = defaultdict(list)
            for r in group:
                by_cycle[r["cycle"]].append(r[when][depth]["balanced"])
            xs = sorted(by_cycle)
            ys, sems = zip(*(mean_sem(by_cycle[x]) for x in xs))
            ax.errorbar(
                np.asarray(xs) + offset,
                ys,
                yerr=sems,
                marker=marker,
                markersize=4.2,
                capsize=2.2,
                elinewidth=0.95,
                linewidth=1.5,
                color=color,
                label=label,
            )
        ax.set_title(f"{depth}-step probe", pad=5)
        ax.set_xlabel("Refresh cycle")
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.grid(True, axis="y")
    axes[0].set_ylabel("Event-balanced MAE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_fig(fig, "fig2_prediction_error")


def build_fig3_shift_and_joint(rows: list[dict], summary: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Action-distribution JS divergence across arms
    for arm in ("full", "heads", "frozen"):
        group = [r for r in rows if r["task"] == "door" and r["arm"] == arm]
        by_cycle = defaultdict(list)
        for r in group:
            by_cycle[r["cycle"]].append(r["policy_js"] * 1000.0)  # millinats for clean tick labels
        xs = sorted(by_cycle)
        ys, sems = zip(*(mean_sem(by_cycle[x]) for x in xs))
        ax1.errorbar(
            xs,
            ys,
            yerr=sems,
            marker=ARM_MARKERS[arm],
            markersize=4.5,
            capsize=2.3,
            elinewidth=1.0,
            linewidth=1.55,
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
        )
    ax1.set_title("(a) Old-actor action shift on DoorKey-6x6", pad=6)
    ax1.set_xlabel("Refresh cycle")
    ax1.set_ylabel("JS divergence ($\\times 10^{-3}$ nats)")
    ax1.set_xticks([1, 2, 3, 4, 5, 6])
    ax1.grid(True, axis="y")
    ax1.legend(frameon=False, loc="upper right")

    # Panel (b): Seed-level 1-step delta MAE vs fixed-actor delta success
    xs = [r["delta_balanced_mae_1"] * 1000.0 for r in summary]
    ys = [r["delta_model_success_S10_minus_S00"] * 100.0 for r in summary]
    ax2.set_xlim(-1.0, 1.85)
    ax2.set_ylim(-2.8, 0.8)
    ax2.axvspan(-1.0, 0.0, ymin=0.0, ymax=(0.0 - (-2.8)) / (0.8 - (-2.8)),
                color="#E8F1F8", alpha=0.65, zorder=0)
    ax2.axhline(0.0, color="#444444", linewidth=0.85, linestyle="--", zorder=1)
    ax2.axvline(0.0, color="#444444", linewidth=0.85, linestyle="--", zorder=1)
    ax2.text(-0.92, -2.55, "Hypothesized\nquadrant", fontsize=7.8, color="#3A5A78",
             va="bottom", ha="left", style="italic")

    offsets = {0: (6, -3), 1: (-38, 6), 2: (6, 5)}
    for row, xi, yi in zip(summary, xs, ys):
        s = row["seed"]
        ax2.scatter(xi, yi, color=SEED_COLORS[s], s=48, edgecolor="white", linewidth=0.6, zorder=3)
        dx, dy = offsets.get(s, (5, 5))
        ax2.annotate(f"Seed {s}", (xi, yi), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.2, color="#222222")
    ax2.set_title("(b) Seed-level $\\Delta\\mathrm{MAE}_1$ vs. $\\Delta_{\\mathrm{model}}$", pad=6)
    ax2.set_xlabel("1-step $\\Delta$ balanced MAE ($\\times 10^{-3}$)")
    ax2.set_ylabel("Fixed-actor $S_{10} - S_{00}$ (pp)")
    ax2.grid(True, alpha=0.4)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig3_shift_and_joint")


def build_fig4_qualitative_pair() -> None:
    meta = json.loads((HIST_ROOT / "report" / "qualitative_pair.json").read_text(encoding="utf8"))
    items = []
    for label, actions in (
        ("Old model ($M_0, \\pi_0$)", meta["old_actions"]),
        ("Refreshed model ($M_1, \\pi_0$)", meta["new_actions"]),
    ):
        frames, times, steps, success = replay_frames("door", meta["level"], actions)
        items.append((label, frames, times, steps, success))

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for row_idx, (label, frames, times, steps, success) in enumerate(items):
        status = "Solved" if success else "Failed"
        for col_idx, ax in enumerate(axes[row_idx]):
            frame = frames[min(col_idx, len(frames) - 1)]
            ax.imshow(frame, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.75)
            ax.set_title(f"$t = {times[min(col_idx, len(times) - 1)]}$", fontsize=8.8, pad=4)
        axes[row_idx][0].set_ylabel(
            f"{label}\n{status} ({steps} steps)",
            fontsize=8.5,
            rotation=0,
            labelpad=56,
            va="center",
            ha="center",
        )
    fig.subplots_adjust(left=0.22, right=0.99, top=0.92, bottom=0.04, wspace=0.08, hspace=0.32)
    save_fig(fig, "fig4_qualitative_pair")


def build_fig5_followup_sensitivity() -> None:
    with (FOLLOWUP_ROOT / "seed_summary.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))

    labels = {
        "success_model_swap": "Model swap\n$S_{10}-S_{00}$",
        "success_actor_update_on_refreshed_model": "Actor update\n$S_{11}-S_{10}$",
        "success_training_model_choice_evaluated_on_refreshed_model": "$\\pi_{M_1}-\\pi_{M_0}$\n(deploy $M_1$)",
        "success_training_model_choice_evaluated_on_old_model": "$\\pi_{M_1}-\\pi_{M_0}$\n(deploy $M_0$)",
    }
    panels = (
        ("historical", "unused",
         ("success_model_swap", "success_actor_update_on_refreshed_model"),
         "(a) Historical checkpoints\n44 additional configs"),
        ("corrected", "original",
         ("success_model_swap",
          "success_training_model_choice_evaluated_on_refreshed_model",
          "success_training_model_choice_evaluated_on_old_model"),
         "(b) Corrected Cycle-1\noriginal 32 starts"),
        ("corrected", "unused",
         ("success_model_swap",
          "success_training_model_choice_evaluated_on_refreshed_model",
          "success_training_model_choice_evaluated_on_old_model"),
         "(c) Corrected Cycle-1\n44 additional configs"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85), sharey=True,
                             gridspec_kw={"width_ratios": [0.85, 1.15, 1.15]})
    handles = {}
    for ax, (mode, panel, metrics, title) in zip(axes, panels):
        selected = sorted(
            (r for r in rows if r["mode"] == mode and r["panel"] == panel),
            key=lambda r: int(r["seed"]),
        )
        for idx, metric in enumerate(metrics):
            vals = [float(r[metric]) * 100.0 for r in selected]
            mu, sd = mean(vals), stdev(vals)
            ax.errorbar(
                idx, mu, yerr=sd, fmt="_", color="#111111", markersize=7,
                capsize=3, elinewidth=1.1, markeredgewidth=1.4, zorder=2,
            )
            for s, (v, c) in enumerate(zip(vals, SEED_COLORS)):
                h = ax.scatter(
                    idx + (s - 1) * 0.11, v, s=30, color=c,
                    edgecolor="white", linewidth=0.45, zorder=3,
                    label=f"Seed {s}" if idx == 0 else None,
                )
                if idx == 0:
                    handles[f"Seed {s}"] = h
        ax.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--", zorder=1)
        ax.set_xticks(list(range(len(metrics))))
        ax.set_xticklabels([labels[m] for m in metrics], fontsize=7.6)
        ax.set_title(title, fontsize=9.2, pad=6)
        ax.grid(True, axis="y")
        ax.margins(x=0.22)
    axes[0].set_ylabel("Success difference (pp)")
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.0)
    save_fig(fig, "fig5_followup_sensitivity")


def main() -> None:
    configure_style()
    rows = enrich(load_rows(HIST_ROOT))
    controls = json.loads((HIST_ROOT / "controls.json").read_text(encoding="utf8"))
    summary = primary_summary(rows)

    build_fig1_learning_curves(rows, controls)
    build_fig2_prediction_error(rows)
    build_fig3_shift_and_joint(rows, summary)
    build_fig4_qualitative_pair()
    build_fig5_followup_sensitivity()
    print(f"Built 5 publication figures (PDF + PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()

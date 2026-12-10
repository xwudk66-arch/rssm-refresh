"""Rebuild all reported tables and figures from archived metrics JSON."""
import argparse
import csv
from hashlib import sha256
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .grid import make_env, pixels, start
from .settings import ARMS, TASKS, write_json


def load_rows(root):
    rows = []
    for branch in sorted((root / "main").glob("*/seed-*/*")):
        task, seed_name, arm = branch.parts[-3], branch.parts[-2], branch.parts[-1]
        if arm not in ARMS:
            continue
        completion = branch / "complete.json"
        if not completion.exists():
            continue
        complete = json.loads(completion.read_text(encoding="utf8"))
        paths = sorted(branch.glob("cycle-*/metrics.json"))
        if len(paths) != complete["cycles"] or len(paths) != len(complete["cycle_digests"]):
            raise ValueError(f"Completed branch has missing cycle records: {branch}")
        for path in paths:
            cycle = int(path.parent.name.split("-")[-1])
            digest = sha256(path.read_bytes()).hexdigest()
            if digest != complete["cycle_digests"][cycle - 1]:
                raise ValueError(f"Cycle digest mismatch: {path}")
            record = json.loads(path.read_text(encoding="utf8"))
            rows.append({"task": task, "seed": int(seed_name[5:]), "arm": arm, "cycle": cycle,
                         "path": path, "metrics": record})
    return rows


def cell_stats(episodes):
    milestones = {"key": 0, "door": 0, "goal": 0, "none": 0}
    for episode in episodes:
        first_missing = ("none" if episode["success"] else "key" if not episode["key"]
                        else "door" if not episode["door"] else "goal")
        milestones[first_missing] += 1
    return {"n": len(episodes), "success_rate": float(np.mean([e["success"] for e in episodes])),
            "return_mean": float(np.mean([e["reward"] for e in episodes])),
            "key_rate": float(np.mean([e["key"] for e in episodes])),
            "door_rate": float(np.mean([e["door"] for e in episodes])),
            "first_missing_milestone_counts": milestones}


def balanced_mae(probe, depth):
    target = np.asarray(probe["actual"], dtype=float)
    pred = np.asarray(probe["predicted"][str(depth)], dtype=float)
    zero, goal = target <= 0, target > 0
    return {"zero": float(np.abs(target[zero] - pred[zero]).mean()),
            "goal": float(np.abs(target[goal] - pred[goal]).mean()),
            "balanced": float(.5 * (np.abs(target[zero] - pred[zero]).mean()
                                     + np.abs(target[goal] - pred[goal]).mean()))}


def enrich(rows):
    output = []
    for row in rows:
        m = row["metrics"]
        cells = {name: cell_stats(items) for name, items in m["cells"].items()}
        pre = {d: balanced_mae(m["probe_before"], d) for d in (1, 5, 15)}
        post = {d: balanced_mae(m["probe_after"], d) for d in (1, 5, 15)}
        output.append({**{k: row[k] for k in ("task", "seed", "arm", "cycle")},
                       "steps": int(m["train_actions"]), "cells": cells,
                       "mae_before": pre, "mae_after": post,
                       "delta_mae_1": post[1]["balanced"] - pre[1]["balanced"],
                       "policy_js": float(m["policy_js"]),
                       "probe_before": m["probe_before"], "probe_after": m["probe_after"],
                       "record": m, "path": row["path"]})
    return output


def mean_sem(values):
    values = np.asarray(values, dtype=float)
    sem = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.
    return float(values.mean()), sem


def save_csv(path, records, fields):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def first_metric(rows, task, arm, seed, key):
    group = sorted((r for r in rows if r["task"] == task and r["arm"] == arm and r["seed"] == seed),
                   key=lambda r: r["cycle"])
    if not group:
        return None
    return group[0]["cells"][key]["success_rate"]


def learning_curve(rows, controls, out):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(10.8, 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    colors = {"frozen": "#6c757d", "heads": "#d98c00", "full": "#1769aa"}
    for ax, task in zip(axes, TASKS):
        for arm in ARMS:
            series = defaultdict(list)
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            for seed in sorted({r["seed"] for r in group}):
                seq = sorted((r for r in group if r["seed"] == seed), key=lambda r: r["cycle"])
                if not seq:
                    continue
                xs = [0]
                ys = [seq[0]["cells"]["old_old"]["success_rate"]]
                steps = 0
                for r in seq:
                    steps += r["steps"]
                    xs.append(steps)
                    ys.append(r["cells"]["new_new"]["success_rate"])
                for x, y in zip(xs, ys):
                    series[x].append(y)
            if series:
                xvals = sorted(series)
                means, errors = zip(*(mean_sem(series[x]) for x in xvals))
                ax.errorbar(xvals, means, yerr=errors, marker="o", capsize=2,
                            label=arm, color=colors[arm], linewidth=1.8)
        if controls and task in controls:
            for name, style in (("random", ":"), ("shortest_path", "--")):
                val = controls[task][name]["success_rate"]
                ax.axhline(val, linestyle=style, color="#444444", alpha=.6, linewidth=1,
                           label=f"{name.replace('_', ' ')} control")
        ax.set_title(task.replace("_", " ").title())
        ax.set_xlabel("Online environment steps")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Held-out success rate")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_learning_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def prediction_figure(rows, out):
    group = [r for r in rows if r["task"] == "door" and r["arm"] == "full"]
    if not group:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharex=True)
    for ax, depth in zip(axes, (1, 5, 15)):
        for when, color, offset in (("mae_before", "#6c757d", -.08),
                                    ("mae_after", "#1769aa", .08)):
            by_cycle = defaultdict(list)
            for r in group:
                by_cycle[r["cycle"]].append(r[when][depth]["balanced"])
            xs = sorted(by_cycle)
            ys, es = zip(*(mean_sem(by_cycle[x]) for x in xs))
            ax.errorbar(np.asarray(xs) + offset, ys, yerr=es, marker="o", capsize=2,
                        color=color, label="before refresh" if when == "mae_before" else "after refresh")
        ax.set_title(f"{depth}-step reward MAE")
        ax.set_xlabel("Refresh cycle")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Event-balanced absolute error")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2_prediction_error.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def shift_figure(rows, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    colors = {"frozen": "#6c757d", "heads": "#d98c00", "full": "#1769aa"}
    for arm in ARMS:
        group = [r for r in rows if r["task"] == "door" and r["arm"] == arm]
        by_cycle = defaultdict(list)
        for r in group:
            by_cycle[r["cycle"]].append(r["policy_js"])
        if by_cycle:
            xs = sorted(by_cycle)
            ys, es = zip(*(mean_sem(by_cycle[x]) for x in xs))
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=2, label=arm,
                        color=colors[arm])
    ax.set(xlabel="Refresh cycle", ylabel="Actor action shift (JS, nats)",
           title="Old actor's action shift after full RSSM refresh")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_policy_shift.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def primary_summary(rows):
    output = []
    for seed in sorted({r["seed"] for r in rows if r["task"] == "door" and r["arm"] == "full"}):
        group = sorted((r for r in rows if r["task"] == "door" and r["arm"] == "full" and r["seed"] == seed),
                       key=lambda r: r["cycle"])
        if not group:
            continue
        model_effect = [r["cells"]["new_old"]["success_rate"]
                        - r["cells"]["old_old"]["success_rate"] for r in group]
        adapt_new = [r["cells"]["new_new"]["success_rate"]
                     - r["cells"]["new_old"]["success_rate"] for r in group]
        adapt_old = [r["cells"]["old_new"]["success_rate"]
                     - r["cells"]["old_old"]["success_rate"] for r in group]
        output.append({"seed": seed, "cycles": len(group),
                       "delta_balanced_mae_1": float(np.mean([r["delta_mae_1"] for r in group])),
                       "delta_model_success_S10_minus_S00": float(np.mean(model_effect)),
                       "actor_gain_new_model_S11_minus_S10": float(np.mean(adapt_new)),
                       "actor_gain_old_model_S01_minus_S00": float(np.mean(adapt_old)),
                       "joint_negative_cycles": int(sum((r["delta_mae_1"] < 0)
                                                        and (r["cells"]["new_old"]["success_rate"]
                                                             < r["cells"]["old_old"]["success_rate"])
                                                        for r in group)),
                       "initial_success": group[0]["cells"]["old_old"]["success_rate"],
                       "final_success": group[-1]["cells"]["new_new"]["success_rate"]})
    return output


def joint_figure(summary, out):
    if not summary:
        return
    x = [r["delta_balanced_mae_1"] for r in summary]
    y = [r["delta_model_success_S10_minus_S00"] for r in summary]
    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    ax.axhline(0, color="#555", linewidth=.9)
    ax.axvline(0, color="#555", linewidth=.9)
    ax.scatter(x, y, color="#1769aa", s=60)
    for row, xi, yi in zip(summary, x, y):
        ax.annotate(f"seed {row['seed']}", (xi, yi), xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    ax.set(xlabel="Change in 1-step balanced reward MAE",
           ylabel="Model-only change in success (S10 - S00)",
           title="Primary paired effect by training seed")
    ax.grid(alpha=.18)
    fig.tight_layout()
    fig.savefig(out / "fig4_joint_effect.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def replay_frames(task, level, actions):
    env = make_env(task)
    ep = start(env, level)
    frames = [ep.images[0]]
    snapshot_steps = sorted(set((0, math.ceil(len(actions) / 3),
                                 math.ceil(2 * len(actions) / 3), len(actions))))
    targets = set(snapshot_steps[1:])
    times = [0]
    for i, action in enumerate(actions):
        done = ep.step(env, action)
        elapsed = i + 1
        if elapsed in targets or done:
            frames.append(ep.images[-1])
            times.append(elapsed)
        if done:
            actions = actions[:i + 1]
            break
    env.close()
    return frames, times, len(actions), bool(any(r > 0 for r in ep.rewards))


def failure_figure(rows, out):
    group = sorted((r for r in rows if r["task"] == "door" and r["arm"] == "full"),
                   key=lambda r: (r["seed"], r["cycle"]))
    if not group:
        return
    selected = None
    for r in group:
        old = r["record"]["cells"]["old_old"]
        new = r["record"]["cells"]["new_old"]
        for i, (a, b) in enumerate(zip(old, new)):
            if a["success"] != b["success"]:
                selected = (r, i, True)
                break
        if selected:
            break
    if selected is None:
        r = group[0]
        selected = (r, 0, False)
    r, index, changed = selected
    a = r["record"]["cells"]["old_old"][index]
    b = r["record"]["cells"]["new_old"][index]
    items = []
    for label, episode in (("old model", a), ("refreshed model", b)):
        frames, times, steps, success = replay_frames("door", episode["level"], episode["actions"])
        items.append((label, frames, times, steps, success))
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 4.8))
    for row_index, (label, frames, times, steps, success) in enumerate(items):
        for col, ax in enumerate(axes[row_index]):
            frame = frames[min(col, len(frames) - 1)]
            ax.imshow(frame)
            ax.axis("off")
            ax.set_title(f"t={times[min(col, len(times) - 1)]}", fontsize=8)
    title = ("First success-discordant paired episode" if changed
             else "First paired episode; no success discordance observed")
    fig.suptitle(f"Fixed-actor model swap: {title}\n"
                 f"seed={r['seed']}, cycle={r['cycle']}, test-panel episode={index + 1}/32, level={a['level']}",
                 y=.98, fontsize=11)
    for y, (label, _, _, steps, success) in zip((.64, .23), items):
        fig.text(.015, y, f"Old actor +\n{label}\nsuccess={success}\nsteps={steps}",
                 va="center", ha="left", fontsize=8)
    fig.subplots_adjust(left=.14, right=.995, top=.82, bottom=.02, wspace=.02, hspace=.06)
    fig.savefig(out / "fig5_qualitative_pair.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    write_json(out / "qualitative_pair.json", {"task": "door", "arm": "full", "seed": r["seed"],
              "cycle": r["cycle"], "panel_index": index, "success_discordance": changed,
              "level": a["level"], "old_success": a["success"], "new_success": b["success"],
              "old_snapshot_steps": items[0][2], "new_snapshot_steps": items[1][2],
              "old_actions": a["actions"], "new_actions": b["actions"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="experiment output root containing main/ and controls.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.root / "report"
    out.mkdir(parents=True, exist_ok=True)
    raw_rows = load_rows(args.root)
    if not raw_rows:
        raise SystemExit("No complete, digest-verified branches found; refusing to analyze partial runs.")
    rows = enrich(raw_rows)
    controls_path = args.root / "controls.json"
    controls = json.loads(controls_path.read_text()) if controls_path.exists() else None
    learning_curve(rows, controls, out)
    prediction_figure(rows, out)
    shift_figure(rows, out)
    primary = primary_summary(rows)
    joint_figure(primary, out)
    failure_figure(rows, out)
    cycle_table = []
    for r in rows:
        item = {"task": r["task"], "seed": r["seed"], "arm": r["arm"],
                "cycle": r["cycle"], "online_steps": r["steps"],
                "mae1_before": r["mae_before"][1]["balanced"],
                "mae1_after": r["mae_after"][1]["balanced"],
                "mae1_delta": r["delta_mae_1"], "policy_js": r["policy_js"]}
        for key, label in (("old_old", "S00"), ("new_old", "S10"),
                           ("old_new", "S01"), ("new_new", "S11")):
            cell = r["cells"][key]
            item[label] = cell["success_rate"]
            item[f"return_{label}"] = cell["return_mean"]
            if r["task"] == "door":
                for milestone, count in cell["first_missing_milestone_counts"].items():
                    item[f"first_missing_{milestone}_{label}"] = count
        cycle_table.append(item)
    save_csv(out / "cycle_metrics.csv", cycle_table, list(cycle_table[0]))
    save_csv(out / "primary_seed_summary.csv", primary, list(primary[0]) if primary else
             ["seed", "cycles", "delta_balanced_mae_1", "delta_model_success_S10_minus_S00"])
    write_json(out / "analysis_summary.json", {"cycle_count": len(rows),
              "tasks": sorted({r["task"] for r in rows}), "arms": sorted({r["arm"] for r in rows}),
              "primary_door_full_by_seed": primary, "controls": controls,
              "source_metrics": [str(r["path"]) for r in rows]})
    print(f"Analyzed {len(rows)} completed cycle records; figures and tables: {out}")


if __name__ == "__main__":
    main()

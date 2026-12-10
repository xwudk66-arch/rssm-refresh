"""Recompute paired experimental contrasts from the frozen archive, with stdlib only."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "artifacts/2026-12-10_full"
TASKS = ("door", "empty")
ARMS = ("frozen", "heads", "full")
CELLS = {"S00": "old_old", "S10": "new_old", "S01": "old_new", "S11": "new_new"}
PAIRS = {"model": ("S00", "S10"), "actor_new": ("S10", "S11"),
         "actor_old": ("S00", "S01"), "joint": ("S00", "S11")}


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_main(root, controls):
    verified = read(root / "validation.json")["verified_metric_sha256"]
    records = defaultdict(list)
    paths_seen = set()
    for task, arm, seed in product(TASKS, ARMS, range(3)):
        branch = root / "main" / task / f"seed-{seed}" / arm
        complete = read(branch / "complete.json")
        if complete["cycles"] != 6 or len(complete["cycle_digests"]) != 6:
            raise ValueError(f"Incomplete branch {branch}")
        previous = None
        for cycle, expected in enumerate(complete["cycle_digests"], 1):
            path = branch / f"cycle-{cycle:02d}" / "metrics.json"
            rel = path.relative_to(root).as_posix()
            content = path.read_bytes()
            if verified[rel] != expected or hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Raw digest mismatch: {rel}. Preserve original LF on checkout.")
            m = json.loads(content)
            if m["cycle"] != cycle or m["train_actions"] != 4000:
                raise ValueError(f"Unexpected cycle schedule in {rel}")
            if previous is not None and previous["cells"]["new_new"] != m["cells"]["old_old"]:
                raise ValueError(f"Adjacent endpoints differ: {rel}")
            for episodes in m["cells"].values():
                if [e["level"] for e in episodes] != controls[task]["levels"]:
                    raise ValueError(f"Panel pairing failed: {rel}")
            paths_seen.add(rel)
            records[task, arm, seed].append(m)
            previous = m
    if paths_seen != set(verified) or len(paths_seen) != 108:
        raise ValueError("Validation manifest and study matrix differ")
    return records


def first_missing(ep):
    if ep["success"]:
        return "success"
    if not ep["key"]:
        return "key"
    if not ep["door"]:
        return "door"
    return "goal"


def paired_rows(cells, ids):
    rows = []
    for contrast, (old, new) in PAIRS.items():
        pairs = list(zip(cells[old], cells[new], strict=True))
        by_status = defaultdict(list)
        for a, b in pairs:
            by_status[(a["success"], b["success"])].append(b["reward"] - a["reward"])
        gain = by_status[False, True]
        loss = by_status[True, False]
        both = by_status[True, True]
        neither = by_status[False, False]
        failures_before, successes_before = len(neither) + len(gain), len(both) + len(loss)
        row = dict(**ids, contrast=contrast, n=len(pairs),
                   failure_both=len(neither), gain=len(gain), loss=len(loss), success_both=len(both),
                   gain_per_initial_failure=len(gain)/failures_before if failures_before else None,
                   loss_per_initial_success=len(loss)/successes_before if successes_before else None,
                   success_delta=(len(gain)-len(loss))/len(pairs),
                   return_delta=mean(b["reward"]-a["reward"] for a, b in pairs),
                   return_from_gains=sum(gain)/len(pairs), return_from_losses=sum(loss)/len(pairs),
                   return_from_shared_success=sum(both)/len(pairs))
        rows.append(row)
    return rows


def probe_rows(records, ids):
    rows = []
    for depth in (1, 5, 15):
        errors = defaultdict(list)
        for m in records:
            if m["probe_before"]["actual"] != m["probe_after"]["actual"]:
                raise ValueError("Probe targets differ across refresh")
            for phase in ("before", "after"):
                probe = m[f"probe_{phase}"]
                pairs = list(zip(probe["actual"], probe["predicted"][str(depth)], strict=True))
                by_class = {"goal": [abs(y-p) for y, p in pairs if y > 0],
                            "zero": [abs(y-p) for y, p in pairs if y == 0]}
                if any(len(items) != 32 for items in by_class.values()):
                    raise ValueError("Unexpected endpoint balance")
                for label, items in by_class.items():
                    errors[label, phase].append(mean(items))
                errors["balanced", phase].append(mean(mean(items) for items in by_class.values()))
        for label in ("zero", "goal", "balanced"):
            before, after = (mean(errors[label, phase]) for phase in ("before", "after"))
            rows.append(dict(**ids, depth=depth, endpoint=label, before=before, after=after,
                             after_minus_before=after-before))
    return rows


def main(root, out):
    controls = read(root / "controls.json")
    records = load_main(root, controls)
    out.mkdir(exist_ok=True, parents=True)
    panel, outcome, flips, probes, milestones, sensitivity, contrast_rows = [], [], [], [], [], [], []
    by_seed = {}
    for task in TASKS:
        levels = Counter(controls[task]["levels"])
        split = read(root / "main" / task / "seed-0/warm/complete.json")["split_counts"]
        panel.append(dict(task=task, n_slots=sum(levels.values()), unique_resets=len(levels),
                          min_slots_per_reset=min(levels.values()), max_slots_per_reset=max(levels.values()),
                          **{f"unique_{key}": v for key,v in split.items()}))
    for (task, arm, seed), trajectory in records.items():
        ids = dict(task=task, arm=arm, seed=seed)
        cells = {key: [ep for m in trajectory for ep in m["cells"][name]]
                 for key, name in CELLS.items()}
        curve = [mean(ep["success"] for ep in trajectory[0]["cells"]["old_old"])]
        curve.extend(mean(ep["success"] for ep in m["cells"]["new_new"]) for m in trajectory)
        auc = mean((a+b)/2 for a,b in zip(curve, curve[1:]))
        summary = dict(**ids, auc_success=auc, initial_success=curve[0], final_success=curve[-1])
        for cell, items in cells.items():
            summary[f"{cell}_mean_return"] = mean(ep["reward"] for ep in items)
            summary[f"{cell}_mean_success"] = mean(ep["success"] for ep in items)
            if task == "door":
                bins = Counter(first_missing(ep) for ep in items)
                milestones.append(dict(**ids, cell=cell, total=len(items), **{
                    key: bins[key] for key in ("key", "door", "goal", "success")}))
        pairs = paired_rows(cells, ids)
        flips.extend(pairs)
        summary.update({r["contrast"] + "_success_delta":r["success_delta"] for r in pairs})
        summary["interaction"] = summary["actor_new_success_delta"] - summary["actor_old_success_delta"]
        probes.extend(probe_rows(trajectory, ids))
        by_seed[task,arm,seed] = summary
        outcome.append(summary)

    for task in TASKS:
        for pair in (("full","frozen"), ("full","heads"), ("heads","frozen")):
            for metric in ("final_success", "auc_success", "S11_mean_return"):
                deltas = [by_seed[task,pair[0],s][metric] - by_seed[task,pair[1],s][metric]
                          for s in range(3)]
                contrast_rows.append(dict(task=task, contrast=f"{pair[0]}_minus_{pair[1]}",
                    metric=metric, **{f"seed_{i}":v for i,v in enumerate(deltas)},
                    mean=mean(deltas), sample_sd=stdev(deltas)))
        for arm in ARMS:
            for metric in ("model_success_delta", "actor_new_success_delta", "interaction"):
                values = [by_seed[task,arm,s][metric] for s in range(3)]
                sensitivity.append(dict(task=task, arm=arm, metric=metric, mean=mean(values),
                    sample_sd=stdev(values), **{
                        f"omit_seed_{s}":mean(v for i,v in enumerate(values) if i!=s)
                        for s in range(3)}))
    tables = {"panel":panel,"seed_outcomes":outcome,"paired_transitions":flips,
              "reward_probe_by_class":probes,"doorkey_milestones":milestones,
              "paired_arm_comparisons":contrast_rows,"seed_sensitivity":sensitivity}
    for name, rows in tables.items():
        write(out/f"{name}.csv", rows)
    print(f"Verified 108 raw SHA-256 digests and wrote {len(tables)} tables in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out or args.root / "supplement")

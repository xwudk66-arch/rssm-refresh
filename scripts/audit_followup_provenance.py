#!/usr/bin/env python3
"""Cross-anchor archived follow-up outputs to the pinned main-run records."""

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    repo = Path(__file__).resolve().parents[1]
    main_root = repo / "artifacts/2026-12-10_full"
    followup_root = repo / "artifacts/2026-12-10_review-v2/review-v2-torch213"
    main_validation = read(main_root / "validation.json")
    prior_replay_validation = read(followup_root / "validation.json")

    pinned_commit = "1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9"
    require(main_validation["source_commit"] == pinned_commit,
            "main validation does not identify the pinned historical source")
    require(prior_replay_validation["status"] == "PASS"
            and prior_replay_validation["simulator_replayed_episodes"] == 8496,
            "archived simulator replay validation is missing or failed")

    code_hashes = {
        name: sha256(repo / name)
        for name in ("refresh/review_experiment.py", "refresh/probes.py", "dreamer/behaviour.py")
    }
    runtime_lines = (followup_root / "runtime.txt").read_text(encoding="utf8").splitlines()
    runtime = dict(line.split("=", 1) for line in runtime_lines if "=" in line)
    hardware = (followup_root / "hardware.csv").read_text(encoding="utf8")
    require(runtime.get("gpu_count") == "2", "follow-up runtime does not record two GPUs")
    require(hardware.count("NVIDIA GeForce RTX 4090") == 2,
            "follow-up hardware does not record two RTX 4090 GPUs")

    original_design = read(main_root / "main/door/seed-0/warm/design.json")
    original_panel = read(followup_root / "historical/seed-0/job.json")["original_levels"]
    expected_additional = [
        level for level in original_design["levels"]["test"] if level not in original_panel
    ]
    require(len(original_panel) == 32 and len(set(original_panel)) == 32,
            "unexpected original DoorKey panel")
    require(len(expected_additional) == 44 and len(set(expected_additional)) == 44,
            "unexpected additional DoorKey panel in pinned design")

    metric_manifest = main_validation["verified_metric_sha256"]
    checked_historical_cycles = 0
    checked_job_manifests = 0
    for mode in ("historical", "corrected"):
        require({p.name for p in (followup_root / mode).glob("seed-*") if p.is_dir()}
                == {f"seed-{s}" for s in range(3)},
                f"{mode} results do not contain exactly seeds 0, 1 and 2")
        for seed in range(3):
            folder = followup_root / mode / f"seed-{seed}"
            job = read(folder / "job.json")
            require(job["mode"] == mode and job["seed"] == seed,
                    f"wrong job identity: {folder}")
            require(job["original_levels"] == original_panel,
                    f"original panel differs: {folder}")
            require(job["unused_levels"] == expected_additional,
                    f"additional panel differs from pinned test catalog: {folder}")
            require(job["code_sha256"] == code_hashes,
                    f"source code hash differs: {folder}")
            require(job["pytorch"] == runtime.get("torch")
                    and "RTX 4090" in job["device"],
                    f"runtime or device metadata differs: {folder}")
            checked_job_manifests += 1

            if mode == "historical":
                require({p.name for p in folder.glob("cycle-*.json")}
                        == {f"cycle-{c:02d}.json" for c in range(1, 7)},
                        f"historical cycle files are incomplete: {folder}")
                warm = read(main_root / "main/door" / f"seed-{seed}" / "warm/complete.json")
                prior_weight = warm["weight_sha256"]
                completion = read(main_root / "main/door" / f"seed-{seed}" / "full/complete.json")
                require(completion["cycles"] == 6,
                        f"pinned historical chain is incomplete: seed {seed}")
                for cycle in range(1, 7):
                    output = read(folder / f"cycle-{cycle:02d}.json")
                    metric_path = (main_root / "main/door" / f"seed-{seed}" / "full"
                                   / f"cycle-{cycle:02d}/metrics.json")
                    rel_metric = metric_path.relative_to(main_root).as_posix()
                    metric_digest = sha256(metric_path)
                    metric = read(metric_path)
                    require(metric_manifest.get(rel_metric) == metric_digest
                            == completion["cycle_digests"][cycle - 1]
                            == output["metric_sha256"],
                            f"historical metric does not match pinned manifest: {metric_path}")
                    require(output["old_sha256"] == prior_weight
                            and output["new_sha256"] == metric["weight_sha256"],
                            f"historical checkpoint chain differs: {folder}, cycle {cycle}")
                    require(set(output["cells"]) == {"old_old", "new_old", "old_new", "new_new"},
                            f"historical crossover cell missing: {folder}, cycle {cycle}")
                    expected_episode_levels = expected_additional * 2
                    for cell, episodes in output["cells"].items():
                        require([ep["level"] for ep in episodes] == expected_episode_levels,
                                f"historical episode panel differs: {folder}, cycle {cycle}, {cell}")
                    prior_weight = output["new_sha256"]
                    checked_historical_cycles += 1
            else:
                record = read(folder / "record.json")
                require(record["seed"] == seed and len(record["cells"]) == 6,
                        f"corrected run is missing a seed or comparator: {folder}")
                for cell, panels in record["cells"].items():
                    require(set(panels) == {"original", "unused"},
                            f"corrected panel missing: {folder}, {cell}")
                    require([ep["level"] for ep in panels["original"]] == original_panel,
                            f"corrected original panel differs: {folder}, {cell}")
                    require([ep["level"] for ep in panels["unused"]]
                            == expected_additional * 2,
                            f"corrected additional panel differs: {folder}, {cell}")

    output = {
        "status": "PASS",
        "audit_type": "local provenance cross-anchor; no simulator replay repeated",
        "historical_source_commit": pinned_commit,
        "historical_cycles_cross_anchored": checked_historical_cycles,
        "job_manifests_checked": checked_job_manifests,
        "expected_additional_configuration_count": len(expected_additional),
        "runtime_device": runtime.get("torch"),
        "hardware": "2 x NVIDIA GeForce RTX 4090",
        "simulator_replay_status": "PASS in archived remote validation.json",
        "simulator_replayed_episodes": prior_replay_validation["simulator_replayed_episodes"],
        "code_sha256": code_hashes,
    }
    target = followup_root / "cross_anchor_audit.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    print(f"PASS: cross-anchored {checked_historical_cycles} historical cycles and "
          f"{checked_job_manifests} job manifests; prior replay validation covers "
          f"{output['simulator_replayed_episodes']} episodes. Wrote {target}")


if __name__ == "__main__":
    main()

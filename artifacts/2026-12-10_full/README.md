# Full MiniGrid study record

This directory contains the non-binary result record for the completed full-schedule experiment reported in `paper/report.md`.

## Provenance

- Training source revision: `1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9`.
- Base PyTorch DreamerV3 implementation: `d926eec3b015f1d3e27925711e24413824f5cf2b`.
- Schedule: DoorKey and Empty; training seeds 0, 1, and 2; frozen, heads-only, and full refresh; six cycles per branch.
- Validation record: `validation.json` records six warm-ups, 18 completed branches, 108 digest-verified cycle metrics, paired test panels, balanced probes, negative-control checks, and held-out controls.
- Runtime metadata: `hardware.csv`, `system.txt`, `pip-freeze.txt`, branch manifests, and completion records.

## Contents

- `main/`: branch manifests, completion metadata, per-cycle metrics, and worker logs.
- `profile/`: development-only profile metadata and records used for the pre-outcome budget decision.
- `report/`: cycle and seed summaries, analysis summary, held-out panels, and five figures regenerated from metric JSON.
- `controls.json`: random and privileged shortest-path controls on the held-out panels.
- `launcher.log`, `decision.json`, and `complete.json`: schedule selection and launch record.

Checkpoint weights and replay arrays are intentionally excluded from this GitHub record. SHA-256 digests are retained in the run metadata; they permit integrity checks on the original artifacts but do not reconstruct those binary files.

To reproduce analysis from the saved run metrics, follow the ordered commands in the repository README. Aggregate uncertainty is calculated across the three training seeds after averaging each seed's six cycles.

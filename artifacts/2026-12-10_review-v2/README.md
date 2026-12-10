# Follow-up evidence: corrected loss and unused test configurations

This directory contains the post-audit sensitivity run, kept separate from the historical six-cycle study in artifacts/2026-12-10_full/.

## Contents

- review-v2-torch213/historical/: paired evaluation of the three historical DoorKey full-refresh checkpoint chains on the 44 configurations not used in the original 32-start test panel, with two shared action-noise draws per configuration.
- review-v2-torch213/corrected/: three fresh one-cycle corrected-loss runs. Each includes raw evaluation episodes, job metadata, and model/replay hashes.
- review-v2-torch213/seed_summary.csv and group_summary.csv: per-seed contrasts and mean/sample-SD aggregates.
- review-v2-torch213/validation.json: remote validation record.
- review-v2-torch213/cross_anchor_audit.json: local independent check tying all 18 historical metrics back to the pinned main-run validation manifest and checking the exact additional panel and six job manifests.
- review-v2-torch213/figures/fig6_followup_sensitivity.png: seed-level follow-up figure regenerated from the archived summary.
- runtime.txt, hardware.csv, pip-freeze.txt, start_utc.txt, and per-job logs: runtime and execution provenance.
- SHA256SUMS.txt: local SHA-256 manifest for the shareable evidence files.

## Validation and runtime

The follow-up ran on two NVIDIA RTX 4090 GPUs with PyTorch 2.13.0+cu132, CUDA 13.2, Gymnasium 1.1.1, MiniGrid 3.0.0, and NumPy 1.26.4. Corrected jobs took 304.7–315.0 seconds each; historical reevaluations took 75.3–77.0 seconds each. The staged GPU critical path was approximately 13 minutes, excluding provisioning, environment setup, CPU validation, and file transfer.

The remote validator reported PASS, verified all 18 historical checkpoint cycles against the original checkpoint tree, checked all three corrected seeds and their code/runtime metadata, and replayed 8,496 recorded episodes in the simulator. A separate local audit then cross-anchored all 18 historical metric hashes against the pinned main-run validation manifest, checked that every job used the exact same additional test panel and pinned follow-up code/runtime/hardware metadata, and verified the 6 corrected comparator records. The remote archive SHA-256 was checked after transfer. Job records contain the source hashes used by the follow-up.

Large model weights and binary replay buffers are intentionally excluded. The corrected-run records retain their hashes, but the binary states cannot be restored from this repository alone. The historical training weights also remain external to this archive; their evaluation outputs and validation record are retained here.

## Interpretation boundary

The 44 configurations are additional configurations from the existing test catalog; the DoorKey static layouts overlap training layouts. They do not constitute map-level held-out generalization. The historical weights were trained under PyTorch 2.5.0+cu124, whereas the reevaluation ran under PyTorch 2.13.0+cu132. Corrected runs use three seed labels reused from the original study and cover one cycle rather than six. These results are reported as a separate sensitivity analysis and must not be pooled with, or used to isolate the effect of, the historical critic correction.

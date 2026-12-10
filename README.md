# RSSM Refresh

This repository contains a small, code-audited study of how a visual-control actor responds when its recurrent state-space model (RSSM) is refreshed. The study is a diagnostic, not a new RL algorithm or a claim about general model-based control.

## Main study and artifacts

The two-task historical matrix completed on 2026-12-10 with DoorKey and Empty, three seeds, three update arms, and six cycles. The source pin is `1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9`; the PyTorch DreamerV3 port is pinned to [`d926eec`](https://github.com/m-barker/dreamerv3-pytorch/commit/d926eec3b015f1d3e27925711e24413824f5cf2b). It ran on two RTX 4090 GPUs with PyTorch 2.5.0+cu124. See [`paper/report.md`](paper/report.md) and [`artifacts/2026-12-10_full/`](artifacts/2026-12-10_full/).

A later source audit found that the historical critic loss broadcast continuation weights across imagined states. The archived six-cycle results retain that code and must be interpreted as implementation-specific pilot evidence. The current HEAD corrects the per-state weighting. The corrected one-cycle matched-replay follow-up and the additional-configuration evaluation are archived separately in [`artifacts/2026-12-10_review-v2/`](artifacts/2026-12-10_review-v2/) after job, provenance and simulator-replay validation. That follow-up uses PyTorch 2.13.0+cu132; it is not pooled with the historical matrix, whose training used PyTorch 2.5.0+cu124.

Large checkpoints and binary replay buffers are excluded from Git. The review follow-up archive preserves raw evaluation episodes, seeds, software/hardware records, source hashes, summary tables, validation output and plots. Re-running its historical-checkpoint evaluation requires the original checkpoint tree; the saved results do not.

## Reproduce the historical matrix

The helper scripts were added after the historical source pin. Create a worktree for the historical code and call the helpers from the current checkout:

```bash
git worktree add ../rssm-historical 1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9
cd ../rssm-historical
bash /path/to/rssm-refresh/scripts/setup.sh
source .venv/bin/activate
RSSM_COMMIT=1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9 \
  bash /path/to/rssm-refresh/scripts/run_study.sh runs/study "$(($(date +%s)+21600))"
python -m refresh.baselines --root runs/study
python -m refresh.validate --root runs/study
python -m refresh.analyze --root runs/study
python -m refresh.summarize --root runs/study
```

The helper records `system.txt`, `pip-freeze.txt`, `hardware.csv` and `launcher.log`, which the validator requires. `setup.sh` installs PyTorch 2.5.0+cu124 and the pinned project requirements. The six-hour deadline above is an example; choose a deadline appropriate for the rented host.

## Reproduce the corrected follow-up

Run from the current repository HEAD, using a two-GPU environment matching the saved runtime, and point to the original checkpoint tree:

```bash
python -m pip install -r requirements.txt
bash scripts/run_review_followup.sh /path/to/original/artifacts/2026-12-10_full \
  artifacts/review-followup
```

The script records its runtime, hardware, package list and project commit; trains three corrected one-cycle seeds; re-evaluates each historical checkpoint chain; computes seed-level summaries; checks source and checkpoint digests; and replays the recorded simulator episodes before writing `validation.json`. The follow-up output directory must be empty. To reproduce the archived post-study analysis exactly, use PyTorch 2.13.0+cu132, Gymnasium 1.1.1, MiniGrid 3.0.0 and NumPy 1.26.4, as recorded in the artifact directory.

## Review and handoff

- [`paper/scientific_review.md`](paper/scientific_review.md): evidence limits and publication-readiness assessment.
- [`paper/review_sources.md`](paper/review_sources.md): focused source checks and their coverage.
- [`paper/gemini_handoff.md`](paper/gemini_handoff.md): Gemini prompt and exact files to provide.
- [`paper/references.bib`](paper/references.bib): bibliography metadata.

The report should not be described as ready for direct SCI Q2/Q3 submission. The study is small, its primary matrix contains a documented training-objective defect, the corrected comparison is one cycle, and the evaluation does not hold out DoorKey maps. The report is suitable as a carefully qualified UROP technical draft and as a basis for a larger corrected study.

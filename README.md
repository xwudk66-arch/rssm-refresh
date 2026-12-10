# RSSM Refresh

This project studies how a visual control policy responds when its recurrent state-space model is refreshed. The planned comparison uses a Dreamer-style agent in MiniGrid DoorKey and Empty, paired model/actor evaluation, a readout-only control, and held-out reward-prediction probes.

## Reproduction

The model implementation is pinned to [DreamerV3-Pytorch commit `d926eec`](https://github.com/m-barker/dreamerv3-pytorch/commit/d926eec3b015f1d3e27925711e24413824f5cf2b). On a CUDA 12.4 Linux host with two GPUs, run:

```bash
bash scripts/setup.sh
RSSM_COMMIT="$(git rev-parse HEAD)" bash scripts/run_study.sh runs/study <unix-epoch-deadline>
```

The setup script installs PyTorch 2.5.0+cu124 and the pinned `requirements.txt`. The launcher profiles development-only jobs and chooses the largest predeclared feasible schedule. It reserves 15 minutes for validation and archival.

After the runs, execute these commands in order:

```bash
python -m refresh.baselines --root runs/study
python -m refresh.validate --root runs/study
python -m refresh.analyze --root runs/study
python -m refresh.summarize --root runs/study
```

The validator checks matrix completeness, provenance, artifact digests, paired evaluation panels, and negative-control invariants. The verified source bibliography is in `paper/references.bib`; the analyzer rebuilds cycle-level CSV tables and report figures from the archived metrics. The summarizer first averages cycles within each seed, then reports means, standard deviations, and standard errors across the three seeds. Model checkpoints and replay files are intentionally excluded from Git; manifests, per-cycle results, controls, analysis outputs, source revision, and the final English report belong in the project record.


No empirical result is claimed until it appears in a completed run record. The detailed protocol and dated research log are maintained in the user's Obsidian vault.

## Completed study record

The full two-task study completed on 2026-12-10. Read the English technical report in [`paper/report.md`](paper/report.md) and the archived run metadata, validated per-cycle metrics, seed-level summaries, controls, and figures in [`artifacts/2026-12-10_full/`](artifacts/2026-12-10_full/). The report distinguishes measured final success from cycle-averaged paired effects and treats all three-seed uncertainty descriptively. Model checkpoints and replay arrays are not committed; see the artifact README for the retained provenance and limits.

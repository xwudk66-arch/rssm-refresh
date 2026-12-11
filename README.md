# RSSM Refresh

Code, archived experiment outputs, and technical report for **Actor Compatibility after RSSM Refresh: A Code-Audited Paired Diagnostic in MiniGrid** by **WU XIRAN**.

This repository measures the immediate closed-loop impact of refreshing a discrete recurrent state-space model (RSSM) using a paired old/new model $\times$ old/new actor crossover ($S_{00}, S_{10}, S_{01}, S_{11}$) in visual MiniGrid `DoorKey-6x6` and `Empty-Random-6x6`.

## Report & Artifacts

| Deliverable | Path | Description |
|---|---|---|
| **Final PDF (10 pp.)** | [`paper/main.pdf`](paper/main.pdf) | Compiled NeurIPS/ICLR-style technical report |
| **LaTeX source** | [`paper/main.tex`](paper/main.tex) | Manuscript source (`newtx`, `booktabs`, `natbib`) |
| **Revised Markdown** | [`paper/gemini_revised_report.md`](paper/gemini_revised_report.md) | Markdown mirror of the final report |
| **Claim-to-source map** | [`paper/claim_source_map.md`](paper/claim_source_map.md) | Audit table mapping every number to raw CSV/JSON keys |
| **Publication figures** | [`paper/figures/`](paper/figures/) | Vector PDF and 300-DPI PNG figures built from archived data |
| **Historical draft** | [`paper/report.md`](paper/report.md) | Preserved pre-editorial evidence draft |
| **Scientific review & bib** | [`paper/scientific_review.md`](paper/scientific_review.md), [`paper/references.bib`](paper/references.bib) | Evidence-scope review and 13 verified citations |

## Repository Structure

```text
.
├── dreamer/                 # Pinned DreamerV3-PyTorch port (d926eec) with corrected critic weighting at HEAD
├── refresh/                 # Crossover protocol, MiniGrid wrappers, replay mixing, probes, and validators
├── scripts/                 # Reproduction launchers, paired audits, provenance checks, and figure builders
│   └── build_paper_figures.py
├── paper/                   # Final LaTeX source, compiled PDF, vector figures, Markdown, and audit docs
├── artifacts/
│   ├── 2026-12-10_full/     # Historical 6-cycle matrix (PyTorch 2.5.0+cu124, commit 1e0b8a6, 108 cycles)
│   └── 2026-12-10_review-v2/# Unpooled follow-up (PyTorch 2.13.0+cu132, 44 additional configs + corrected Cycle-1)
└── requirements.txt
```

## Key Findings & Provenance Note

- **Historical six-cycle matrix** (`artifacts/2026-12-10_full/`, commit `1e0b8a6`, PyTorch `2.5.0+cu124`, 2$\times$ RTX 4090, 85.3 min): On `DoorKey-6x6`, full refresh improved final $S_{11}$ success from $20.8 \pm 4.8\%$ to $51.0 \pm 1.8\%$ (vs. $14.6 \pm 6.5\%$ heads-only, $11.5 \pm 10.0\%$ frozen). Fixed-actor swap $S_{10} - S_{00}$ averaged $-1.39 \pm 0.80$ pp while 1-step event-balanced reward MAE rose $+0.00082 \pm 0.00060$ (refuting the joint directional hypothesis) and 15-step MAE rose $+0.0275 \pm 0.0084$. Same-cycle actor updating ($S_{11} - S_{10}$) gained $+6.42 \pm 1.20$ pp. `Empty-Random-6x6` began at 100% after demonstration-assisted warm-up.
- **Audited critic defect:** In historical commit `1e0b8a6`, continuation weights $(N,1)$ broadcasted against per-state critic losses $(N,)$, averaging to $\bar{w}\bar{\ell}$ rather than $N^{-1}\sum_i w_i\ell_i$. Current repository HEAD fixes this elementwise weighting.
- **Post-study sensitivity checks** (`artifacts/2026-12-10_review-v2/`, PyTorch `2.13.0+cu132`, kept unpooled): Re-evaluating historical checkpoints on 44 unused `DoorKey` test configurations flipped $S_{10} - S_{00}$ to $+1.20 \pm 2.37$ pp ($S_{11} - S_{10}$ remained $+4.04 \pm 2.69$ pp). A corrected-loss one-cycle matched-replay fork showed $+4.17 \pm 12.63$ pp for $\pi_{M_1} - \pi_{M_0}$ under $M_1$ deployment on the original 32 starts and $+11.74 \pm 6.56$ pp on the additional 44 configurations.

Large model checkpoints and binary replay buffers are excluded from Git; all raw per-cycle metrics, episode action sequences, manifests, validation outputs, and SHA-256 digests are preserved.

## Rebuild Figures, PDF, and Audits

```bash
# Verify all 108 historical SHA-256 digests and follow-up cross-anchor provenance
python scripts/audit_paired_results.py --root artifacts/2026-12-10_full --out /tmp/audit_check
python scripts/audit_followup_provenance.py artifacts/2026-12-10_review-v2/review-v2-torch213 \
  --historical artifacts/2026-12-10_full

# Rebuild vector PDF/PNG figures from archived artifacts (leaves artifacts/ untouched)
python scripts/build_paper_figures.py

# Compile LaTeX manuscript to paper/main.pdf
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Reproduce Training Runs

### 1. Historical six-cycle matrix (`1e0b8a6`, PyTorch 2.5.0+cu124)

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

### 2. Corrected one-cycle matched-replay follow-up (HEAD, PyTorch 2.13.0+cu132)

```bash
python -m pip install -r requirements.txt
bash scripts/run_review_followup.sh /path/to/original/artifacts/2026-12-10_full \
  artifacts/review-followup
```

Re-running the historical-checkpoint evaluation inside `run_review_followup.sh` requires the external binary checkpoint tree; the archived metrics and validation results do not.

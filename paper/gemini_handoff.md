# Gemini handoff: final editorial pass

The manuscript and artifact pointers below are English-only. Give Gemini access to the GitHub repository or attach these files. It does not need SSH credentials.

## Copyable prompt

You are an exacting academic editor for a compact reinforcement-learning paper. Revise the English technical report in `paper/report.md` for clarity and a concise ICLR/NeurIPS/CoRL technical-report style. Keep it within 12 pages after formatting, including references. Write your proposed revision to `paper/gemini_revised_report.md`; do not edit raw experiment artifacts, summaries, validation output, or citation metadata. Preserve the current draft as the evidence record.

Scientific constraints:
1. Use only numbers and claims supported by the listed raw records, CSVs, code, and validation files. Do not invent or interpolate results, curves, seed counts, confidence intervals, or significance tests. Keep mean ± sample SD across three seed-level effects distinct from variation over episodes, cycles, or action-noise draws.
2. Preserve the negative primary hypothesis and the historical critic broadcast defect. The historical six-cycle results are implementation-specific pilot evidence; shared actor–critic gradient clipping means the defect could also affect actor gradients.
3. Keep the historical study and corrected one-cycle follow-up separate. The follow-up reuses seed labels, changes PyTorch runtime and training coverage, and does not isolate the critic correction. The additional 44 configurations share static DoorKey layouts with training and are not map-level held-out data.
4. Explain that historical S01 evaluates an actor trained on M1 under M0; it is not an actor trained on M0. Use the corrected matched-replay cells for fixed-deployment actor-training contrasts.
5. Do not claim that reward error mediates success or that replay drift, primacy bias, plasticity loss, or representation drift caused an outcome. They are possible mechanisms not tested here.
6. Retain the limitations: three seeds, demonstration-assisted initialization, ceiling-limited Empty, shared maps, scripted modal-prior reward probe, changed observation context across probe depth, zero-state replay windows, fixed 50% warm replay, dual unimix in the historical KL calculation, unavailable scale/loss-component traces, and missing binary checkpoints/replay archives in Git.
7. Use only the real cited sources already in `paper/references.bib` and `paper/review_sources.md`. Do not add a citation unless its bibliographic details and claim are verified. Do not claim novelty or journal readiness beyond the evidence.
8. Keep the main conclusions proportionate. The study is suitable as a technical report after this pass. `paper/scientific_review.md` explains why it is not ready for direct SCI Q2/Q3 submission; prose polishing alone cannot resolve those evidence gaps.

Return the revised Markdown, then a short change log and a claim-to-source map listing the exact artifact path and CSV column/JSON key or source lines for every numerical statement. Flag any sentence you cannot verify instead of silently rewriting it.

## Resources, in reading order

| Purpose | Repository path |
|---|---|
| Current complete manuscript draft | `paper/report.md` |
| Independent scientific/submission review | `paper/scientific_review.md` |
| Prior-work/source verification notes | `paper/review_sources.md` |
| BibTeX and verified reference entries | `paper/references.bib` |
| Historical study overview and reproduction details | `artifacts/2026-12-10_full/README.md` and root `README.md` |
| Historical raw run metrics and paired episode records | `artifacts/2026-12-10_full/main/` |
| Historical controls, decision, validation and source manifest | `artifacts/2026-12-10_full/controls.json`, `decision.json`, `validation.json`, `system.txt`, `pip-freeze.txt`, `hardware.csv` |
| Main study plots and generated CSV summaries | `artifacts/2026-12-10_full/report/` |
| Recomputed paired contrasts, event classes, milestones, sensitivity | `artifacts/2026-12-10_full/supplement/` |
| Corrected-loss and additional-configuration follow-up overview | `artifacts/2026-12-10_review-v2/README.md` |
| Follow-up raw episode records, seed/group CSVs, validation, local provenance cross-anchor and runtime | `artifacts/2026-12-10_review-v2/review-v2-torch213/` |
| Follow-up figure | `artifacts/2026-12-10_review-v2/review-v2-torch213/figures/fig6_followup_sensitivity.png` |
| Historical numeric audit script | `scripts/audit_paired_results.py` |
| Follow-up aggregation, validation, provenance cross-anchor and plotting | `scripts/summarize_review_experiment.py`, `scripts/validate_review_experiment.py`, `scripts/audit_followup_provenance.py`, `scripts/plot_review_experiment.py` |
| Source code for experimental protocol and report figures | `refresh/review_experiment.py`, `refresh/probes.py`, `refresh/replay.py`, `refresh/analyze.py`, `dreamer/behaviour.py`, `dreamer/world_model.py` |

Binary model weights and replay buffers are not included in Git. The follow-up records and validation describe hashes for the omitted warm-start files; do not imply that those weights can be restored from this checkout.

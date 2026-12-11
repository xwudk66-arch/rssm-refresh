# Editorial Change Log & Claim-to-Source Map

This document accompanies `paper/main.tex` (compiled to `paper/main.pdf`) and `paper/gemini_revised_report.md`, while preserving `paper/report.md` untouched as the historical evidence draft.

## Summary of Editorial & Technical Fixes

1. **Equation & symbol cleanup (`FIX-1`):** Separated real environment time index $t$ from imagination rollout offset $\tau \in \{0,\dots,H-1\}$; fixed cumulative continuation weight indexing to $w_0 = 1$, $w_\tau = \prod_{j=0}^{\tau-1}\hat{c}_j$; unified $w_i$ across actor and critic objectives.
2. **Deduplication (`FIX-2`, `FIX-3`):** Consolidated the $N \times N$ critic broadcast explanation into Section 3.1; removed the duplicate summary paragraph in Section 5.2; integrated per-seed `DoorKey` numbers (including Seed 2 $S_{01} = 38.54\% > S_{11} = 35.42\%$), cycle split, and `doorkey_milestones.csv` failure shifts.
3. **Publication tables & vector figures (`FIX-4`, `FIX-5`):** Generated 5 vector PDF + 300-DPI PNG figures in `paper/figures/` via `scripts/build_paper_figures.py` reading solely from `artifacts/` (zero bytes altered in `artifacts/`); fixed `fig4_qualitative_pair` row spacing, corrected `fig3` panel titles, and added Table 2 (class-wise reward probe decomposition) and native-return columns in Tables 1 and 3.
4. **Prose tightening (`FIX-6`):** Removed repetitive defensive disclaimers and boilerplate transitions while preserving every scientific constraint from `paper/gemini_handoff.md`.

## Claim-to-Source Map

| Numerical claim in manuscript | Exact source file | Column / JSON key / source lines |
|---|---|---|
| `1,126,481` total params (`1,023,639` world + `102,842` actor-critic) | `artifacts/2026-12-10_full/main/door/seed-0/warm/manifest.json` | `param_counts` (also verified from `dreamer/config/model/1m.yaml`) |
| `h_t in R^512`, `z_t in {0,1}^{32x4}`, 51 bins on `[-1,1]`, `lr=3e-4`, `H=15`, `lambda=0.95`, `cont_horizon=100`, `free_nats=1.0`, `ent_weight=3e-4`, `ema=0.02`, grad clips `100` / `1000` | `dreamer/config/model/base.yaml`, `dreamer/config/model/1m.yaml`, `dreamer/behaviour.py`, `dreamer/world_model.py` | Config keys & loss/optimizer definitions |
| Historical critic broadcast `(N,1) * (N,) -> (N,N)` vs corrected `(N,)` | `dreamer/behaviour.py` (commit `1e0b8a6` vs HEAD) | Critic loss computation in `ActorCritic.update` |
| Split counts: DoorKey `352/75/76` tuples (`36/34/32` grids); Empty `42/9/9` | `artifacts/2026-12-10_full/supplement/panel.csv`, `main/*/seed-0/warm/complete.json` | `unique_train`, `unique_dev`, `unique_test`, `split_counts` |
| Warm-up `16,000` actions (`8k` expert, `4k` $\epsilon=0.2$, `4k` random), `800/200/200` updates; mid-episode warm windows `94.3%` DoorKey, `86.0%` Empty | `refresh/settings.py`, `refresh/run.py`, `refresh/replay.py` | Warm-up schedule constants and deterministic buffer enumeration |
| Runtime `5,118 s` (`85.3 min`), 2x RTX 4090, PyTorch `2.5.0+cu124` | `artifacts/2026-12-10_full/launcher.log`, `system.txt`, `pip-freeze.txt`, `hardware.csv` | Launcher elapsed time & environment manifests |
| Controls: Random `0/32` (DoorKey), `6/32` (Empty); Shortest-path `32/32` (`12.16` mean steps DoorKey) | `artifacts/2026-12-10_full/controls.json` | `door.random`, `door.shortest_path`, `empty.random`, `empty.shortest_path` |
| Table 1: all historical `Final S11`, `S10-S00`, `S11-S10`, `S11 Return`, `Delta MAE_1`, `Delta MAE_15` | `artifacts/2026-12-10_full/report/group_summary.csv` | `final_success_mean/sd`, `model_only_success_delta_mean/sd`, `actor_gain_refreshed_model_mean/sd`, `mean_S11_return_mean/sd`, `balanced_mae_delta_1/15_mean/sd` |
| Per-seed DoorKey full-refresh (`S00/S10/S01/S11`, `S01=38.54% > S11=35.42%` in Seed 2, interaction `+1.74 +/- 4.43 pp`) | `artifacts/2026-12-10_full/report/seed_level_summary.csv` | Rows `door,full,0..2` |
| DoorKey `S11` milestones: `key` `117/103/118 -> 38/24/31`, `door` `45/47/45 -> 56/77/84` | `artifacts/2026-12-10_full/supplement/doorkey_milestones.csv` | Rows `door,frozen,0..2,S11` vs `door,full,0..2,S11` (`key`, `door`) |
| Paired transitions (`71` gains, `79` losses, `150/576 = 26.04%`, `202 -> 194`, return `0.17323 -> 0.18161`, `+0.05842 - 0.05410 + 0.00405`, `123` shared solves) | `artifacts/2026-12-10_full/supplement/paired_transitions.csv` | Rows `door,full,0..2,model` (`gain`, `loss`, `success_both`, `return_from_*`) |
| Action divergence (`545/576`, `20/576` step 0, median step `8`, shared-solve steps `31.44 -> 30.09`) | `artifacts/2026-12-10_full/main/door/seed-*/full/cycle-*/metrics.json` | Computed over `cells.old_old` vs `cells.new_old` action lists |
| Table 2: class-wise `zero` vs `goal` MAE at depths 1, 5, 15 | `artifacts/2026-12-10_full/supplement/reward_probe_by_class.csv` | Rows `door,full,0..2` (`before`, `after`, `after_minus_before`) |
| Signed goal errors (`+0.17900 -> +0.18074` depth 1; `-0.16711 -> -0.26774` depth 15); world loss `7.690 -> 6.568`; Empty/frozen Seed 0 imagination loss `2.004 -> 1.341` | `artifacts/2026-12-10_full/main/*/seed-*/**/cycle-*/metrics.json` | `probe_before/after.predicted`, `world_loss`, `imag_loss` |
| Policy JS shift `0.00153 +/- 0.00065` nats (full), `0` (heads & frozen) | `artifacts/2026-12-10_full/report/group_summary.csv` | `policy_js_mean`, `policy_js_sd` |
| Qualitative pair: Seed 0, Cycle 1, Level 226, panel `2/32`, `64` vs `32` steps | `artifacts/2026-12-10_full/report/qualitative_pair.json` | `seed`, `cycle`, `level`, `panel_index`, `old_actions`, `new_actions` |
| Table 3: Historical 44 additional configs & Corrected Cycle-1 matched-replay (success pp, native return, probe deltas `0.00175 +/- 0.00310` & `0.00225 +/- 0.00715`) | `artifacts/2026-12-10_review-v2/review-v2-torch213/group_summary.csv` & `seed_summary.csv` | `mean`, `sd`, `seed0..2` for `historical/unused`, `corrected/original`, `corrected/unused` |
| Follow-up validation (`8,496` replayed episodes, PyTorch `2.13.0+cu132`) | `artifacts/2026-12-10_review-v2/review-v2-torch213/validation.json`, `runtime.txt`, `cross_anchor_audit.json` | `replayed_episodes`, `status` |

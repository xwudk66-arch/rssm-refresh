# Scientific review and submission decision

## Recommendation

**Accept as a UROP technical report after correction. Hold the journal submission.** The within-checkpoint intervention answers a meaningful question: changing the recurrent state estimator can change the behavior of an actor whose weights are fixed. Common reset conditions and action draws improve the comparison. The frozen and readout-only controls verify that the deployment path is insensitive to changes confined to the heads. The analysis preserves a failed directional hypothesis and yields a reproducible measurement design. The main journal obstacle is the evidence that this diagnostic reveals a reproducible practical effect across implementations, initializations, and environments.

**JCR Q2 or Q3.** The current draft is scientifically premature as a full article at either tier. A narrower scientific-validity venue could become plausible once the corrected implementation, a non-ceiling task beyond the current small grids, uncertainty across independent seeds, and a compute-matched comparator establish what an experimenter learns from the diagnostic. An exact tier depends on the accepted ranking system, year, and category. The official sources and fit assessment are in [review_sources.md](review_sources.md).

## Major findings and disposition

| Finding | Consequence and revision |
|---|---|
| The historical critic loss weights an N-element loss by an N×1 continuation tensor. | Broadcasting creates N×N products and implements mean weight times mean loss. The original evidence describes a specific implementation. Preserve the raw records and historical revision, disclose the issue in the main text, and treat the corrected experiment as a separate sensitivity check. |
| The 32 DoorKey test episodes use 32 configurations. Empty uses 9 configurations for 32 episodes. DoorKey's original test configurations share board layouts with training. | Describe the split as held-out grid/pose/heading tuples. The new panel checks additional tuples drawn from the same split and a fresh action-noise key. It does not measure transfer to novel maps. |
| Historical S01 evaluates the refreshed-model-trained actor with the old model. | It estimates deployment compatibility. It cannot answer whether training on the old model would have given as much improvement. The corrected follow-up branches the same actor and optimizer state and trains one copy with each model using shared real replay. |
| Three training seeds and six repeated cycles per seed. | Keep each seed visible. Describe variability and panel sensitivity. Episode pairs, repeated action draws, crossovers, and cycles measure a single trained trajectory repeatedly. Report no significance claims based on those repeats. |
| Historical full and control arms collect their own data after the first cycle. | Long-run curves compare training regimes, including feedback through different replay. They cannot locate the mechanism of improvement at an individual later update. The corrected experiment holds first-cycle real replay fixed. |
| Endpoint reward MAE conflates positive and negative errors and uses a scripted bank with modal prior rollouts. | Report class-wise error, held-out success, and native return. Qualify any long-horizon statement as specific to the probe and depth. A model swap may alter both state estimates and action coupling. Measured action divergence does not establish mediation. |
| Empty starts at the ceiling and the DoorKey warm-up uses privileged demos. | Present Empty as a check for deterioration. The work measures adaptation after demonstration-assisted warm-up. The shortest-path planner establishes solvability and is an oracle reference. |
| Prediction quality and downstream return have prior empirical precedent. | Cite Lambert et al. (2020) and contextualize newer component-freeze studies. Scope the contribution to old/new actor/model cross-evaluation within a stationary training task, including the heads-only deployment control and matched-replay actor comparison. |

## Evidence required for a stronger journal manuscript

1. Predeclare a meaningful paired effect size and repeat the corrected comparison with independent training seeds. Use at least one additional non-ceiling task with more varied layouts and a held-out map or task-family split. Evaluate on multiple action draws per map and keep training-seed uncertainty distinct from panel sensitivity.
2. Repeat the equal replay and equal update-count fork at several checkpoints, then check results with an independently maintained implementation. Include immediate swap, actor retrained on the old model, actor retrained on the refreshed model, and readout-only training.
3. Measure goal-event error and native return alongside success. If claiming latent incompatibility as a mechanism, add a predeclared intervention that addresses it directly, such as action distillation on matched histories before retraining, and compare it with a matched update budget.

These are journal-strengthening requirements for the proposed claims. The numerical results from the review follow-up are in the report and its archived tables.

## Final disposition after the follow-up

The corrected-loss and unused-configuration results are now integrated in Section 5.5 of paper/report.md and archived under artifacts/2026-12-10_review-v2/. The follow-up validator reported PASS for all 18 historical checkpoint cycles and three corrected seeds, and replay-checked 8,496 recorded simulator episodes. This resolves the earlier missing-results/completeness blocker.

The main journal recommendation remains **hold direct SCI Q2/Q3 submission**. The follow-up is useful but does not repair the historical six-cycle objective, and it changes runtime and training coverage at the same time as critic weighting. It has only three reused seed labels and one corrected update cycle. Both test panels share DoorKey layouts with training. The contribution remains a careful, implementation-specific diagnostic, not a new learning algorithm or a demonstrated general mechanism.

For a UROP final report, the manuscript is now complete enough for Gemini to provide a separately saved editorial revision. For a journal article, the evidence gaps listed above remain substantive and require new, independently seeded runs on a non-ceiling task with map-level holdout and a multi-checkpoint corrected-loss comparison. No wording change can substitute for those experiments.

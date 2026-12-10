# When Does a Refreshed World Model Help Its Actor?
## A Paired Latent-Imagination Diagnostic in MiniGrid

### Abstract

Dreamer-style agents improve behavior by updating a learned recurrent state-space model (RSSM) and an actor–critic that learns from imagined trajectories. A better-fitting model need not immediately help the policy that was trained against its previous representation. We study this compatibility question with a within-task, paired crossover: after each online data-collection cycle, we evaluate an old or refreshed world model with an old or newly updated actor. We also compare full world-model learning with a frozen-model control and a readout-only control. The experiment uses visual MiniGrid DoorKey and Empty, three training seeds, six refresh cycles, and a fixed 32-episode held-out panel per task.

On DoorKey, refreshing the full model while holding the actor fixed reduced paired success by 1.39 ± 0.80 percentage points when effects are first averaged over cycles within each seed. Yet the same-cycle actor update under the refreshed model gained 6.42 ± 1.20 points over the old actor. The primary prediction-error hypothesis was not supported: one-step event-balanced reward MAE increased by 0.00082 ± 0.00060, rather than falling, and increased in all three seed-level means. At depth 15 the increase was larger (0.0275 ± 0.0084). Empty began at the success ceiling after demonstration-assisted initialization, making it an uninformative test of improvement; the frozen-model arm instead ended below the ceiling in one seed. These descriptive results suggest that, in this compact setting, the actor update was more predictive of control performance than a reduction in reward-prediction error. The small number of seeds, short training schedule, privileged demonstrations, and narrow environments preclude broad claims.

**Keywords:** model-based reinforcement learning, world models, latent imagination, RSSM, Dreamer, policy adaptation, MiniGrid

## 1. Introduction

A learned world model lets an agent reason about possible futures without repeatedly querying the environment. Dreamer learns a recurrent latent state from observations and actions, then improves an actor and critic using trajectories imagined through the model [1, 2]. This arrangement makes model learning and behavior learning mutually dependent: the policy determines which data enter replay, while the representation and dynamics learned from replay determine what the actor sees and imagines.

A practical question follows. When a world model is updated online, does the policy that already uses its representation benefit from that update immediately? Or can a refreshed latent state change the actor’s effective input enough that the actor must be retrained before the model change is useful? A scalar prediction loss alone cannot answer this control question. Even a model with lower average error can alter reward-relevant events, while a model with locally imperfect predictions may still preserve useful action choices.

This report isolates the update interface with a paired world-model/actor crossover. At each refresh cycle, we evaluate four combinations from the same training checkpoint: old model/old actor (S00), new model/old actor (S10), old model/new actor (S01), and new model/new actor (S11). The primary comparison holds the actor fixed and measures the effect of the model refresh, S10 − S00. The two actor-update contrasts, S11 − S10 and S01 − S00, measure actor adaptation with the new and old models, respectively. Full representation updates are compared with a frozen-model arm and a negative control that updates only reward and continuation readouts. A fixed held-out reward probe measures one-, five-, and fifteen-step prediction errors alongside real closed-loop success.

The planned hypothesis was conjunctive: on sparse-reward DoorKey, the full model refresh would reduce event-balanced one-step reward error while reducing success for the same actor. The result is mixed in a diagnostic sense: the fixed actor’s success declined, but one-step error rose for every seed. After updating the actor against the refreshed model, success recovered beyond the old actor’s level. We report these findings as descriptive, task-specific evidence, not as a general rule for model-based control.

Our contribution is a compact measurement protocol rather than a new RL algorithm: a matched within-task crossover over old/new model and actor states, readout-only negative control, and paired prediction/control diagnostics. The scope is intentionally narrow. Recent work already studies online model adaptation during policy learning and actor/model component interventions; we make no priority claim for the broad question of whether policies and models should be updated together [4, 5].

## 2. Related Work

Dreamer turns image observations into a recurrent latent state and trains behavior through imagined trajectories, using value estimates to guide actor learning [1]. DreamerV3 demonstrates that a carefully stabilized version of this recipe can perform across a wide range of tasks with one configuration [2]. Our study adopts this latent-imagination perspective but focuses on a diagnostic that is usually obscured by alternating updates: evaluating an old and a new actor under both an old and a new world model.

MiniGrid provides procedurally generated, goal-oriented tasks with compact visual observations and controlled layouts [3]. DoorKey requires collecting a key, opening a door, and reaching a goal; Empty provides a short navigation task. These tasks allow us to expose reward-relevant milestones while keeping training and evaluation fast. Our results are not intended to represent large-scale robotics or general visual control.

Several recent papers make the surrounding research question more current. DWELL, a 2026 arXiv preprint, explicitly motivates online world-model adaptation by the distribution shift induced by policy updates and includes frozen-versus-adapted model comparisons [4]. Dream Rehearsal studies actor/world-model interventions and retained reward and behavior signals across task sequences [5]. Density-Guided Bootstrap Boundaries addresses a neighboring problem: how far to trust imagined trajectories before bootstrapping from a critic [6]. These works mean we do not claim novelty for freezing an actor, refreshing a model, or worrying about compounding prediction error in isolation. Our narrower distinction is a stationary-task crossover that separately exposes model-only, actor-only, and joint changes under common held-out episode panels, with an event-balanced reward probe and a readout-only control.

## 3. Method

### 3.1 Agent and online refresh

The implementation is based on the PyTorch DreamerV3 port at a pinned source revision [7]. It uses the port’s discrete RSSM and Dreamer-style actor–critic updates, adapted to 32 × 32 RGB inputs, seven MiniGrid actions, and terminal rewards in [0, 1]. The RSSM has a 512-dimensional deterministic state and 32 categorical stochastic factors with four classes each. The visual encoder and decoder use three convolutional scales. The model has 1,126,481 optimized parameters in the recorded run configuration. Reward and value heads use 51 bins over [−1, 1]; Adam uses a learning rate of 3 × 10⁻⁴. The policy is categorical, and actor–critic learning uses imagination horizon H = 15 and λ = 0.95.

At every cycle, the current agent first collects 4,000 environment actions under its deployed policy and adds the resulting episodes to its accumulated replay. We then evaluate S00, record the reward probe, update the selected world-model parameters, evaluate S10, and record the post-update probe. The actor–critic receives 200 imagination updates on replay sampled equally from the warm-up and accumulated online replay. We evaluate S11, then restore the old world model temporarily to evaluate S01 with the updated actor. The next cycle starts from the jointly updated checkpoint. Thus, each within-cycle contrast is paired, whereas later cycles also reflect each branch’s policy-induced data distribution.

Let M₀ and M₁ denote the world model before and after a cycle update, and π₀ and π₁ the old and updated actors. Let S(M, π) be success on the common test panel. We report:

$$
\Delta_{\mathrm{model}} = S(M_1,\pi_0)-S(M_0,\pi_0) = S_{10}-S_{00},
$$

$$
\Delta_{\mathrm{actor,new}} = S(M_1,\pi_1)-S(M_1,\pi_0) = S_{11}-S_{10},
$$

$$
\Delta_{\mathrm{actor,old}} = S(M_0,\pi_1)-S(M_0,\pi_0) = S_{01}-S_{00}.
$$

We also report the joint change S11 − S00. The actor-update interaction is the difference between the two actor contrasts, Δ_actor,new − Δ_actor,old. All effects are first averaged across six cycles within a training seed; means and sample standard deviations are then calculated across the three seeds. Seeds, rather than checkpoints or episodes, are the independent units for descriptive uncertainty.

### 3.2 Update arms and negative controls

Each task/seed is initialized once and branched into three arms:

- **Frozen:** no world-model parameters are updated; the actor–critic still receives 200 updates each cycle.
- **Heads-only:** the RSSM, encoder, and decoder are frozen; only reward and continuation readouts receive 100 world-model updates each cycle.
- **Full:** all world-model components receive 100 updates each cycle.

The heads-only arm tests whether changing task readouts alone changes the deployed actor’s action distribution. For the frozen and heads-only arms, swapping the model with the actor fixed must produce identical trajectories and identical policy distributions under common action noise. The frozen arm must also preserve reward-probe predictions exactly. These invariants held in the validated run.

### 3.3 Reward prediction probe

For each task, we create a fixed bank of 32 held-out initial configurations. A scripted solution after a randomized sequence of turning actions yields one positive-reward endpoint and one zero-reward endpoint per configuration. Thus, each probe has 32 reward-positive and 32 reward-zero observations. At each endpoint, the model filters the true observation/action prefix, then receives the recorded future actions through the modal RSSM prior for depth d ∈ {1, 5, 15}, without later pixels. The reward head predicts the endpoint reward.

We compute absolute error separately on positive and zero endpoints and average the two class means, so the score is balanced even though the sampled distribution emphasizes goal events. The primary diagnostic is ΔMAE_d = MAE_after,d − MAE_before,d; negative values indicate lower error after refresh. For the old actor, we also compare its categorical action distributions on identical observed histories using Jensen–Shannon divergence in nats. These diagnostics are paired measurements, not claims of model calibration or generalization to arbitrary trajectories.

## 4. Experimental Setup

### 4.1 Tasks, observations, and splits

We use MiniGrid-DoorKey-6x6-v0 and MiniGrid-Empty-Random-6x6-v0 [3]. The policy receives partial RGB observations rendered with 4-pixel tiles and nearest-neighbor resized to 32 × 32, plus its prior action through the recurrent state. Episodes end on success or at a 64-step cap. The action repeat is one and the discount is 0.99.

For each task, reset seeds 0–1023 are enumerated and duplicate initial grid/pose/heading configurations are removed. Fingerprints are sorted and assigned to a fixed 70/15/15 train/development/test split. All training seeds share the same task splits. Every policy/model crossover uses the same 32 held-out test configurations and the same action-noise draws. These are held-out initial configurations; room layouts may still share structural features.

### 4.2 Initialization and compute

For each task and training seed 0, 1, or 2, the warm-up replay contains 16,000 training actions: 8,000 shortest-path expert, 4,000 epsilon-perturbed expert (ε = 0.2), and 4,000 random. A privileged breadth-first-search planner supplies the demonstrations. The world model receives 800 updates, the actor receives 200 behavior-cloning updates on expert data, and then 200 imagination actor–critic updates with 128 posterior starts. This shared demonstration-assisted initialization provides a deployable policy for the update-compatibility study. It does not evaluate learning from scratch.

The full schedule consists of six cycles × 4,000 online actions, 100 world-model updates in refresh arms, and 200 actor–critic updates in each arm. Training batches contain eight sequences of length 32. Each cycle evaluates all four crossover cells on 32 episodes and probes the fixed positive/zero endpoint bank. The complete matrix is 2 tasks × 3 seeds × 3 arms, with six shared warm-ups and 18 completed branches. Training ran on a host with two NVIDIA RTX 4090 GPUs, using PyTorch 2.5.0+cu124, Gymnasium 1.1.1, MiniGrid 3.0.0, and NumPy 1.26.4. The measured end-to-end launcher time was 5,118 seconds (about 85 minutes), within the predeclared compute limit. Training provenance is pinned to project commit 1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9 and DreamerV3-Pytorch commit d926eec3b015f1d3e27925711e24413824f5cf2b.

### 4.3 Baselines and validation

We evaluate uniform random actions and a privileged shortest-path planner on the same 32 test episodes. The shortest-path policy is an oracle reference, not a learned baseline. Random policy success was 0/32 on DoorKey and 6/32 on Empty. Shortest-path success was 32/32 on both tasks.

A validator checked source provenance, checkpoint/replay and per-cycle digests, six-cycle completeness, identical held-out panels, balanced 32-positive/32-zero probes, frozen and heads-only negative-control invariants, and held-out controls. It verified all six warm-ups, 18 branches, and 108 cycle records. Checkpoints and replay archives are excluded from the Git record; the validation manifest, per-cycle metric JSON, configuration/branch manifests, controls, and analysis outputs are retained with artifact digests.

## 5. Results

### 5.1 Learning curves and the ceiling task

Figure 1 shows held-out success at initialization and after each online cycle. On DoorKey, the full-refresh arm rose from 20.8% ± 4.8% initial success to 51.0% ± 1.8% at the final cycle, whereas heads-only and frozen arms ended at 14.6% ± 6.5% and 11.5% ± 10.0%. These are descriptive summaries across three seeds, not inferential treatment estimates. On Empty, the full arm began at 100% and ended at 100%; heads-only also ended at 100%. The frozen arm ended at 85.4% ± 25.3%, driven by one seed falling to 56.3% while the other two remained at 100%. Empty is therefore mostly a ceiling/stability check: it cannot show improvement beyond its demonstration-initialized starting point.

![Held-out success across online interactions. Points show seed means; bars show standard error across three seeds.](../artifacts/2026-12-10_full/report/fig1_learning_curves.png)

**Figure 1.** Success after the initial checkpoint and six 4,000-action cycles. Dashed and dotted lines indicate the privileged shortest-path and random controls, respectively.

### 5.2 Paired model and actor effects

The primary DoorKey full-refresh contrasts are summarized in Table 1. With the actor fixed, the refreshed model lowered success by 1.39 ± 0.80 percentage points on average across seed-level cycle means. All three seeds showed a negative model-only mean (−2.08, −1.56, and −0.52 points). In contrast, updating the actor against the refreshed model increased success by 6.42 ± 1.20 points relative to that same refreshed-model/old-actor cell. Updating the actor under the old model yielded +4.69 ± 3.42 points. The joint S11 − S00 change was +5.03 ± 0.80 points.

| Task / arm | Final S11 success (%) | Model-only Δ success (pp) | Actor Δ on refreshed model (pp) | Δ balanced MAE, 1 step | Δ balanced MAE, 15 steps |
|---|---:|---:|---:|---:|---:|
| DoorKey / frozen | 11.5 ± 10.0 | 0.00 ± 0.00 | −1.56 ± 0.90 | 0.00000 ± 0.00000 | 0.0000 ± 0.0000 |
| DoorKey / heads-only | 14.6 ± 6.5 | 0.00 ± 0.00 | −1.04 ± 1.04 | +0.00120 ± 0.00013 | +0.0019 ± 0.0014 |
| DoorKey / full | 51.0 ± 1.8 | −1.39 ± 0.80 | +6.42 ± 1.20 | +0.00082 ± 0.00060 | +0.0275 ± 0.0084 |
| Empty / frozen | 85.4 ± 25.3 | 0.00 ± 0.00 | −2.43 ± 4.21 | 0.00000 ± 0.00000 | 0.0000 ± 0.0000 |
| Empty / heads-only | 100.0 ± 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | −0.00450 ± 0.00196 | +0.0032 ± 0.0050 |
| Empty / full | 100.0 ± 0.0 | −0.17 ± 0.30 | +0.17 ± 0.30 | −0.00440 ± 0.00043 | +0.0148 ± 0.0061 |

**Table 1.** Final success is the last S11 evaluation. Paired success contrasts and probe deltas are averaged over six cycles within each seed, then summarized across three seeds as mean ± sample SD. Success effects are percentage points. The frozen model has zero model and probe change by construction.

The central result is therefore not that a refreshed model immediately helps its existing actor. In DoorKey, the model-only contrast is consistently negative. Instead, the policy update appears necessary to recover and improve behavior after full model refresh. The actor gain was positive under the refreshed model for every seed. The corresponding actor gain under the old model was also positive, but varied more across seeds. The estimated difference between actor gains was +1.74 ± 4.43 percentage points across seeds, too imprecise for a strong synergy claim.

### 5.3 Prediction error versus control performance

The primary hypothesis predicted both lower one-step balanced reward MAE and lower success for the same actor. It was not supported at seed level: ΔMAE₁ was positive in each seed (+0.00087, +0.00139, +0.00020), while S10 − S00 was negative in each seed. Only 3 of 18 individual refresh cycles showed both quantities decreasing together. Figure 4 makes the mismatch visible: all seed points lie in the quadrant where the one-step error increases and the fixed actor’s success decreases. Thus, the refresh degraded fixed-actor behavior without improving this one-step reward metric.

![Reward-prediction error before and after refresh in DoorKey full-refresh runs.](../artifacts/2026-12-10_full/report/fig2_prediction_error.png)

**Figure 2.** Event-balanced reward MAE at three rollout depths across the six refresh cycles, averaged over the three DoorKey seeds. The one- and five-step changes are small; fifteen-step error increases substantially after refresh.

At depth 15, the mean within-seed MAE increase was 0.0275 ± 0.0084, much larger than the one-step change; the five-step increase was 0.00070 ± 0.00085. This pattern is consistent with a long-horizon sensitivity of the diagnostic, but the probe is small, event-balanced, and follows action sequences from a scripted solution. It should not be interpreted as an unbiased estimate of model error under the learned policy’s full state-action distribution.

The old actor’s action-distribution shift after full DoorKey refresh was small but nonzero (mean Jensen–Shannon divergence 0.00153 ± 0.00065 nats). The heads-only arm had exactly zero measured policy shift, as required by the negative control. These data are compatible with small representation changes being behaviorally relevant, but they do not establish that the measured divergence mediates the observed success loss.

![Action-distribution shift after model refresh.](../artifacts/2026-12-10_full/report/fig3_policy_shift.png)

**Figure 3.** Old-actor action-distribution shift on common observed histories. Readout-only changes leave the distribution unchanged; full refresh induces a small nonzero shift.

![Paired prediction-error and fixed-actor success changes by seed.](../artifacts/2026-12-10_full/report/fig4_joint_effect.png)

**Figure 4.** DoorKey full-refresh seed-level means. The hypothesized joint decrease would lie in the lower-left quadrant. Instead, each seed has higher one-step error and lower fixed-actor success after refresh.

### 5.4 Controls and illustrative episode

The random and shortest-path controls delimit task difficulty but should not be treated as matched learning baselines. DoorKey is far from random performance after warm-up; its shortest-path oracle solves all held-out levels in about 12.2 actions on average. Empty is particularly easy for the warm-started policy, matching its 100% initial success and leaving almost no room for gain.

Figure 5 shows the first success-discordant held-out DoorKey episode selected by the preregistered seed/cycle/panel ordering. On level 226, seed 0, cycle 1, the fixed old actor failed after 64 steps under the old model but succeeded in 32 steps under the refreshed model. This episode illustrates that the negative average S10 − S00 contrast coexists with beneficial individual swaps; it was selected by a deterministic rule and is not representative evidence by itself.

![First success-discordant fixed-actor episode for old versus refreshed world model.](../artifacts/2026-12-10_full/report/fig5_qualitative_pair.png)

**Figure 5.** Old actor under the old model (top) and refreshed model (bottom), on the same held-out initial configuration. This illustrative success change does not override the negative seed-level average model-only effect.

## 6. Failure Analysis and Limitations

**The primary mechanism prediction failed.** The predeclared directional hypothesis required an error reduction and a success reduction under the same actor. Instead, the reward error rose in every seed. The full-refresh model-only success loss was modest in absolute terms, and only 3/18 cycle pairs showed simultaneous decreases in both quantities. The experiment therefore does not show that reward-error reduction caused a policy failure; it shows that a model update can lower fixed-actor success without lowering this measured reward error.

**Demonstration-assisted initialization changes the interpretation.** The expert collector uses privileged environment state and shortest-path search. This design creates a policy for the crossover but means we study continued updates after a scripted warm start rather than autonomous discovery. The small DoorKey success values also show that 16,000 warm-up actions and the compact network did not solve the task reliably.

**The secondary task is ceiling-limited.** Empty began at 100% success after initialization and remained there for full refresh. Its apparent lack of treatment effect cannot be generalized to tasks with greater exploration demands or sparse temporal dependencies. Frozen Empty degradation is driven by one seed and requires replication.

**The sample is small and repeated.** There are only three training seeds. The 32 held-out episodes per cell are repeated at each checkpoint, not independent model-training runs. We report seed-level mean ± SD and no significance tests. The cycle-level paired design improves diagnostic precision for these checkpoints but does not compensate for limited seed diversity.

**The reward probe is narrow.** Each probe balances one goal endpoint and one zero-reward endpoint per fixed held-out level, and rolls the prior using modal stochastic states. It does not measure observation reconstruction, latent calibration, transition-state accuracy, uncertainty, or policy-distribution-weighted error. The 15-step endpoint set is conditional on scripted paths and can emphasize states not visited by the online actor.

**Artifact scope.** The repository retains source, per-cycle metrics, evaluation episodes, probes, manifests, digests, controls, and plots. Large model checkpoints and replay archives were excluded, so exact checkpoint restoration from the Git repository alone is unavailable. Re-running the pinned code and schedule is possible, but it is not equivalent to distributing the original binary states.

## 7. Conclusion

This small visual-control study finds that full RSSM refresh and policy improvement should be evaluated separately. On DoorKey, changing the world model alone slightly reduced the old actor’s held-out success, and event-balanced reward error increased rather than decreased. Updating the actor on the refreshed model then produced a positive same-cycle success gain and a higher joint success level. Empty mostly remained at ceiling and offered little evidence about improvement.

The result is a diagnostic caution, not a general verdict on latent world models: reward prediction quality, latent-state compatibility, and closed-loop control can move in different directions, and the deployed actor may need to adapt to a refreshed representation. A stronger follow-up would increase seed count, include tasks with non-saturated initial success and varied reward timing, and track policy-weighted prediction error and latent calibration. The present report establishes a reproducible small-scale crossover and preserves a falsified primary prediction for those next experiments.

## References

[1] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. “Dream to Control: Learning Behaviors by Latent Imagination.” International Conference on Learning Representations (ICLR), 2020. [arXiv:1912.01603](https://arxiv.org/abs/1912.01603).

[2] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. “Mastering Diverse Control Tasks through World Models.” Nature, 640:647–653, 2025. [doi:10.1038/s41586-025-08744-2](https://doi.org/10.1038/s41586-025-08744-2).

[3] Maxime Chevalier-Boisvert et al. “Minigrid & Miniworld: Modular & Customizable Reinforcement Learning Environments for Goal-Oriented Tasks.” Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track, 2023. [doi:10.52202/075280-3209](https://doi.org/10.52202/075280-3209).

[4] Haoxi Li et al. “Vision-Language Agents Can Learn in Their Own Latent Worlds.” arXiv:2610.36925v1, 2026. Preprint. [arXiv](https://arxiv.org/abs/2610.36925).

[5] Gurp Nijjer. “The World Model Remembers, the Actor Forgets: Dream Rehearsal for Continual Model-Based RL.” arXiv:2607.19749v1, 2026. Preprint. [arXiv](https://arxiv.org/abs/2607.19749).

[6] Shashank Gupta and Pilhwa Lee. “Density-Guided Bootstrap Boundaries for Latent World-Model Reinforcement Learning.” arXiv:2610.41022v2, 2026. Preprint. [arXiv](https://arxiv.org/abs/2610.41022).

[7] Matt Barker. PyTorch DreamerV3 implementation, commit d926eec3b015f1d3e27925711e24413824f5cf2b. [GitHub](https://github.com/m-barker/dreamerv3-pytorch/commit/d926eec3b015f1d3e27925711e24413824f5cf2b).


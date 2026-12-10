# Actor Compatibility after RSSM Refresh: A Code-Audited Paired Diagnostic in MiniGrid

### Abstract

Updating a recurrent state-space model (RSSM) can change the latent states on which an actor depends. We measure the immediate closed-loop effect of such a refresh with a paired old/new model × old/new actor crossover in visual MiniGrid DoorKey and Empty. The historical study includes three training seeds, six cycles, a frozen-model control, and a reward/continuation-readout-only control. A source audit found that the historical critic objective broadcast continuation weights across imagined states, so those six-cycle results are implementation-specific pilot evidence rather than a clean estimate for the intended per-state loss. We therefore report two separate checks: a one-cycle, matched-replay comparison under corrected critic weighting and a re-evaluation of historical checkpoints on the 44 configurations not used in the original 32-start test panel. These checks use PyTorch 2.13.0+cu132 and are not pooled with the historical matrix trained under PyTorch 2.5.0+cu124.

On DoorKey, the historical full-refresh matrix lowered fixed-actor success by 1.39 ± 0.80 percentage points (mean ± sample SD across three seed means); the same-cycle actor update under the refreshed model gained 6.42 ± 1.20 points. The predicted one-step event-balanced reward-MAE reduction did not occur: the change was +0.00082 ± 0.00060. In the corrected one-cycle comparison, the refreshed-model actor exceeded the old-model actor by 4.17 ± 12.63 points when both were evaluated under the refreshed model; the estimate varied in sign across three seeds. Empty began at ceiling after demonstration-assisted initialization. The evidence is descriptive and task-specific, with limited seeds, shared maps, and a defective historical critic objective.

**Keywords:** model-based reinforcement learning, world models, latent imagination, RSSM, Dreamer, policy adaptation, MiniGrid

## 1. Introduction

A learned world model lets an agent reason about possible futures without repeatedly querying the environment. Dreamer learns a recurrent latent state from observations and actions, then improves an actor and critic using trajectories imagined through the model [1, 2]. This arrangement makes model learning and behavior learning mutually dependent: the policy determines which data enter replay, while the representation and dynamics learned from replay determine what the actor sees and imagines.

A practical question follows. When a world model is updated online, does the policy that already uses its representation benefit from that update immediately? Or can a refreshed latent state change the actor’s effective input enough that the actor must be retrained before the model change is useful? A scalar prediction loss alone cannot answer this control question. Even a model with lower average error can alter reward-relevant events, while a model with locally imperfect predictions may still preserve useful action choices.

We use an old/new model × old/new actor crossover at every refresh: S00 = (M₀, π₀), S10 = (M₁, π₀), S01 = (M₀, π₁), and S11 = (M₁, π₁). The fixed-actor contrast S10 − S00 measures immediate deployment sensitivity to a refresh; S11 − S10 measures the actor update under M₁. A frozen arm and a reward/continuation-readout-only arm test invariants. We pair closed-loop success and native return with a fixed reward probe, while treating its scripted, modal-prior estimates as a narrow diagnostic.

The directional hypothesis was conjunctive: on sparse-reward DoorKey, a full refresh would reduce event-balanced one-step reward error while reducing fixed-actor success. The historical matrix did not support it: fixed-actor success fell, but one-step error rose in every seed-level mean. Actor updating was followed by a positive within-cycle success contrast. A code audit found that historical critic weighting was incorrect; conclusions are restricted to the logged implementation, and the corrected matched-replay follow-up is not pooled with the historical matrix.

This is a compact measurement study, not a new RL algorithm. It documents a code-specific crossover, readout-only control, prediction/control diagnostics, and a small corrected-loss matched-replay check. Prior work already studies objective mismatch and actor/model component interventions [4–6, 8]; we make no priority claim for the general question of whether models and policies should adapt together.

## 2. Related Work

Dreamer turns image observations into a recurrent latent state and trains behavior through imagined trajectories [1]; DreamerV3 studies a stabilized version across a broad task suite [2]. Value-aware model learning formalizes why prediction error should be weighted by its effect on decisions [9], while MBPO studies how limiting model rollout length can reduce the consequences of model error [10]. We measure deployment sensitivity through all four adjacent actor/model cells and separately compare actors trained against either model on matched replay.

MiniGrid provides procedurally generated, goal-oriented tasks with compact visual observations and controlled layouts [3]. DoorKey requires collecting a key, opening a door, and reaching a goal; Empty provides a short navigation task. These tasks allow us to expose reward-relevant milestones while keeping training and evaluation fast. Our results are not intended to represent large-scale robotics or general visual control.

Lambert et al. show that predictive objectives can mismatch downstream control return [8]. Online RL can also exhibit transient representation effects [11], primacy bias [12], and loss of network plasticity [13]. These studies motivate possible explanations for policy changes under evolving data, but our experiment does not identify any of those mechanisms. Recent preprints study adjacent questions: Dwell examines online world-model adaptation in visual-language agents [4], Dream Rehearsal studies model and actor retention across task sequences [5], and Density-Guided Bootstrap Boundaries adapt the depth of latent imagination [6]. These works rule out a broad novelty claim about component freezing, model adaptation, or horizon error. Our contribution is a code-audited, task-specific crossover and a small matched-replay check.

## 3. Method

### 3.1 Agent and online refresh

The implementation uses the discrete RSSM in a pinned PyTorch DreamerV3 port [7], with 32 × 32 RGB input and seven actions. Its state is \(s_t=(h_t,z_t)\), where \(h_t\in\mathbb{R}^{512}\) and \(z_t\) contains 32 categorical factors with four classes each. The recorded agent has 1,126,481 optimized parameters. Reward and value heads use 51 two-hot bins over [−1,1]. Adam uses learning rate 3 × 10⁻⁴; actor–critic imagination uses horizon H = 15 and λ = 0.95.

For observation oₜ and action aₜ, the recurrent model computes

$$
h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}),\qquad
q_\phi(z_t\mid h_t,o_t),\qquad p_\theta(z_t\mid h_t),
$$

with a reward head \(\hat r_t=R_\theta(h_t,z_t)\) and a continuation head \(\hat c_t=C_\theta(h_t,z_t)\). The target continuation is zero on terminal transitions and 0.99 otherwise (`cont_horizon=100`); discounting therefore enters through a learned head rather than a separate fixed multiplier in the λ-return. The return recursion is

$$
G_t^\lambda=\hat r_{t+1}+\hat c_{t+1}\big[(1-\lambda)V_\xi(s_{t+1})+\lambda G_{t+1}^\lambda\big],
$$

with a critic bootstrap at the final imagined state. The code samples imagined trajectories with gradients disabled and detaches imagined latents. Define the cumulative continuation weight \(w_t=\prod_{j<t}\hat c_j\) and normalized advantage \(A_t=(G_t^\lambda-V_\xi(s_t))/\sigma_R\), where the return normalizer's offset is not subtracted. The categorical actor minimizes

$$
\mathcal{L}_{\pi}=-\mathbb{E}_t\left[w_t\left(\log\pi(a_t\mid s_t)\operatorname{sg}(A_t)+\eta\,\mathcal{H}(\pi(\cdot\mid s_t))\right)\right].
$$

This is a score-function REINFORCE update, not analytic value-gradient backpropagation through the transition model. For \(N=BH=1{,}920\) imagined states, the per-state critic term is the two-hot negative log likelihood of the \(\lambda\)-return plus a slow-target regularizer:

$$
\ell_i=-\log p_\xi(\operatorname{2hot}(G_i^\lambda)\mid s_i)
\;+\;\rho\left[-\log p_\xi(\operatorname{2hot}(\operatorname{sg}(V_{\bar\xi}(s_i)))\mid s_i)\right].
$$

The intended continuation-weighted loss is \(N^{-1}\sum_i w_i\ell_i\). In the historical source, weights had shape \(N\times1\) while \(\ell\) had shape \(N\); broadcasting therefore produced
\[
\mathcal{L}^{\mathrm{hist}}_{\mathrm{critic}}
=\frac{1}{N^2}\sum_{i,j}w_i\ell_j
=\left(\frac{1}{N}\sum_iw_i\right)\left(\frac{1}{N}\sum_j\ell_j\right),
\]
instead of the elementwise weighted mean. Actor and critic losses share one Adam optimizer and a joint gradient-norm clip of 100; world-model gradients are clipped at 1,000. The critic slow-target EMA fraction is 0.02 and the target updates every step.

The configured return normalizer tracks the 5th/95th percentiles and floors the scale at 1.0. The run did not log its quantiles, so the realized scale is unknown. The image reconstruction loss sums squared error over all 3,072 RGB values; both KL terms use a one-nat free-bits floor, with the representation term weighted by 0.1. Training applies 1% categorical unimix when constructing RSSM distributions and again when wrapping their logits for the KL calculation, yielding an effective 1.99% uniform mixture in that loss; rollout sampling mixes once. This behavior is shared by historical and corrected-loss runs, so the follow-up isolates the critic-weight shape correction only.

At each cycle the deployed agent first collects 4,000 actions. It evaluates S00, probes the model, updates selected world-model parameters, evaluates S10 and probes again, then performs 200 actor–critic updates from replay sampled equally from warm-up and accumulated online data. It evaluates S11 and temporarily restores M₀ to evaluate S01. The next cycle starts from the joint state. Within-cycle cells share initial checkpoints and episode panels; later-cycle data distributions reflect each arm's own policies. Evaluation uses posterior-mode latents (`sample_latent=False`), whereas policy updates sample posterior latents. This train/deploy estimator difference is part of the tested code path.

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

The 51-bin two-hot target linearly interpolates between adjacent bins in range and clips out-of-range targets to the endpoint bins. The frequency of critic-return saturation was not logged.

### 3.2 Update arms and negative controls

Each task/seed is initialized once and branched into three arms:

- **Frozen:** no world-model parameters are updated; the actor–critic still receives 200 updates each cycle.
- **Heads-only:** the RSSM, encoder, and decoder are frozen; only reward and continuation readouts receive 100 world-model updates each cycle.
- **Full:** all world-model components receive 100 updates each cycle.

The four historical deployment cells are:

| Cell | Deployed pair | Interpretation |
|---|---|---|
| \(S_{00}\) | \(M_0,\pi_0\) | Baseline before either within-cycle update |
| \(S_{10}\) | \(M_1,\pi_0\) | Immediate model swap with the actor fixed |
| \(S_{01}\) | \(M_0,\pi_1\) | Updated actor deployed on the old model |
| \(S_{11}\) | \(M_1,\pi_1\) | Updated actor deployed on the refreshed model |

In the historical schedule, \(\pi_1\) is always trained with \(M_1\). Therefore \(S_{01}-S_{00}\) is a deployment contrast, not an actor trained on \(M_0\) comparator. The corrected follow-up adds separately trained actors from a shared initialization and real replay, then evaluates each training branch under both deployment models.

The heads-only arm changes only reward and continuation readout networks; the encoder, RSSM and decoder stay frozen. With common random action draws, its representation and fixed-actor trajectories must remain unchanged. The frozen arm must also preserve reward-probe outputs. All specified negative-control invariants held.

A source review found a critic loss weighting defect in the historical implementation. For N = B H imagined states, the continuation weight had shape N × 1 and the per-state two-hot loss shape N, so multiplication broadcast to N × N; the resulting mean is the product of the two batch means, not the intended weighted per-state mean. The historical six-cycle results retain this implementation and are not silently relabelled as corrected. The follow-up uses \(N^{-1}\sum_i c_i\ell_i\), with one continuation weight per state. Since actor and critic share gradient clipping, the historical defect could also rescale actor gradients; its effect is not isolated post hoc.

### 3.3 Reward prediction probe

For each task, the fixed bank contains 32 scripted trajectories from held-out starts: 32 unique DoorKey starts and nine unique Empty starts. Each yields one positive and one zero-reward endpoint. At each endpoint and depth d ∈ {1,5,15}, the model filters a true observation prefix that ends d actions before the target, then predicts from d modal-prior transitions without later pixels. Increasing d therefore changes both open-loop rollout length and the amount of observed context; the depth contrast is not a pure estimate of compounding error.

We compute absolute error in the positive and zero classes separately, then average class means. The diagnostic is \(\Delta\mathrm{MAE}_d=\mathrm{MAE}_{after,d}-\mathrm{MAE}_{before,d}\). For the old actor, we compare categorical action distributions on 64 common scripted histories using Jensen–Shannon divergence. These are narrow paired diagnostics, not calibration estimates or policy-distribution-weighted error.

### 3.4 Post-study sensitivity checks

We ran two checks after auditing the historical code. First, we re-evaluated all three DoorKey full-refresh checkpoint chains on the 44 configurations not used in the original 32-start test panel, with two common action-noise draws per configuration (88 episodes per cell and checkpoint). These are additional configurations within the fixed test catalog, not map-level held-out data; test layouts overlap those used for training. Historical weights were trained with PyTorch 2.5.0+cu124; this sensitivity evaluation used PyTorch 2.13.0+cu132. Second, for each of three seed labels we trained a fresh corrected-loss DoorKey warm start and collected one 4,000-action cycle. From the same starting actor, optimizer state, and recorded real replay, one actor received 200 imagination updates using the old model, and another received 200 updates using the refreshed model after 100 corrected world-model updates. We evaluated both actors under both models on the original 32-start panel and the 88-episode additional-configuration panel. The same seed labels as the historical study are reused; these follow-up runs are reported separately and are not pooled as additional independent seeds. Because runtime, training coverage, and critic weighting all differ from the historical matrix, cross-study contrasts do not isolate the critic correction.

## 4. Experimental Setup

### 4.1 Tasks, observations, and splits

We use MiniGrid-DoorKey-6x6-v0 and MiniGrid-Empty-Random-6x6-v0 [3]. Observations expose a 7 × 7 egocentric tile window rendered at 4 pixels per tile (28 × 28 RGB) and nearest-neighbour upsampled to 32 × 32. Episodes end on success or after 64 actions, with action repeat one. The continuation target implements nominal γ = 0.99 through `cont_horizon=100`; predicted continuation is used in imagined returns.

For each task, reset seeds 0–1023 are deduplicated by initial grid/pose/heading and sorted into a fixed 70/15/15 train/development/test split. All training seeds share these catalogs. The primary panel contains 32 starts: 32 unique DoorKey configurations but only nine unique Empty configurations. Unique catalog counts are 352/75/76 for DoorKey and 42/9/9 for Empty. Every static DoorKey test layout appears in training; held-out units are start configurations, not unseen maps. Evaluation shares uniform action draws across cells. Once actions differ, trajectories and subsequent observations can diverge, so pairwise discordance is conditional on this coupling.

### 4.2 Initialization and compute

For each task and training seed 0, 1, or 2, the warm-up replay contains 16,000 training actions: 8,000 shortest-path expert, 4,000 epsilon-perturbed expert (ε = 0.2), and 4,000 random. A privileged breadth-first-search planner supplies the demonstrations. The world model receives 800 updates, the actor receives 200 behavior-cloning updates on expert data, and then 200 imagination actor–critic updates with 128 posterior starts. This shared demonstration-assisted initialization provides a deployable policy for the update-compatibility study. It does not evaluate learning from scratch.

Each later actor–critic batch draws four 32-step windows from warm replay and four from online replay, so the warm source remains half of every batch while online actions increase from 4,000 to 24,000. Each window begins with a zero recurrent state, including windows that start mid-episode. Across the enumerated valid starts in the deterministic warm buffers, 94.3% of DoorKey windows and 86.0% of Empty windows start mid-episode. The online replay arrays were not archived, so online window-boundary frequencies cannot be reconstructed.

The historical matrix uses six cycles of 4,000 online actions, 100 world-model updates in refresh arms, and 200 actor–critic updates per arm and cycle. Batches contain eight 32-step sequences. The full matrix is 2 tasks × 3 seeds × 3 arms, with six shared warm-ups and 18 branches. It ran on two NVIDIA RTX 4090 GPUs with PyTorch 2.5.0+cu124, Gymnasium 1.1.1, MiniGrid 3.0.0, and NumPy 1.26.4. The launcher elapsed time was 5,118 s (85.3 min). Historical training is pinned to project commit `1e0b8a6d98e3a7f4591808d82e4c2e1e02014ee9` and upstream DreamerV3-PyTorch commit `d926eec3b015f1d3e27925711e24413824f5cf2b`.

### 4.3 Baselines and validation

We evaluate uniform random actions and a privileged shortest-path planner on the same 32 test episodes. The shortest-path policy is an oracle reference, not a learned baseline. Random policy success was 0/32 on DoorKey and 6/32 on Empty. Shortest-path success was 32/32 on both tasks.

A validator checked source provenance, checkpoint/replay and per-cycle digests, matrix completeness, paired panels, reward-probe balance, negative controls, and task controls. It verified six warm-ups, 18 branches, and 108 cycle records. Checkpoints and replay archives are excluded from Git; manifests, raw per-cycle metrics and episode records, controls, analyses, and digests are retained.

## 5. Results

### 5.1 Learning curves and the ceiling task

Figure 1 shows held-out success at initialization and after each online cycle. On DoorKey, the full-refresh arm rose from 20.8% ± 4.8% initial success to 51.0% ± 1.8% at the final cycle, whereas heads-only and frozen arms ended at 14.6% ± 6.5% and 11.5% ± 10.0%. These are descriptive summaries across three seeds, not inferential treatment estimates. On Empty, the full arm began at 100% and ended at 100%; heads-only also ended at 100%. The frozen arm ended at 85.4% ± 25.3%, driven by one seed falling to 56.3% while the other two remained at 100%. Empty is therefore mostly a ceiling/stability check: it cannot show improvement beyond its demonstration-initialized starting point.

![Held-out success across online interactions. Points show seed means; bars show standard error across three seeds.](../artifacts/2026-12-10_full/report/fig1_learning_curves.png)

**Figure 1.** Success after the initial checkpoint and six 4,000-action cycles. Dashed and dotted lines indicate the privileged shortest-path and random controls, respectively.

### 5.2 Paired model and actor effects

The primary DoorKey full-refresh contrasts are summarized in Table 1. With the actor fixed, the refreshed model lowered success by 1.39 ± 0.80 percentage points across seed-level cycle means. Each seed mean was negative (−2.08, −1.56, −0.52 points). Updating the actor against the refreshed model increased success by 6.42 ± 1.20 points relative to S10. The same updated actor evaluated under the old model gained 4.69 ± 3.42 points relative to S00. The actor-update interaction was 1.74 ± 4.43 points; this uncertainty does not support a synergy claim. The joint S11 − S00 change was +5.03 ± 0.80 points.

Across the 576 fixed-actor episode pairs, 71 changed from failure to success and 79 from success to failure (150/576, 26.04% discordant outcomes). Mean success was 202/576 under S00 and 194/576 under S10, a net difference of −8/576 (−1.39 points). Mean native return moved from 0.17323 to 0.18161 (+0.00838), with seed-level changes of +0.02582, +0.00137, and −0.00206. The return difference decomposes into +0.05842 from newly successful episodes, −0.05410 from lost successes, and +0.00405 on the 123 pairs successful under both models. Those shared solves averaged 31.44 actions under S00 and 30.09 under S10; the gained and lost solves are different pairs, so their duration contrast is not paired. These counts depend on common action-noise coupling: 545/576 action sequences diverged at some step and 20/576 differed on the first action; the median first divergent zero-based action index among divergent pairs was 8. Later actions are not matched once histories diverge.

| Task / arm | Final S11 success (%) | Model-only Δ success (pp) | Actor Δ on refreshed model (pp) | Δ balanced MAE, 1 step | Δ balanced MAE, 15 steps |
|---|---:|---:|---:|---:|---:|
| DoorKey / frozen | 11.5 ± 10.0 | 0.00 ± 0.00 | −1.56 ± 0.90 | 0.00000 ± 0.00000 | 0.0000 ± 0.0000 |
| DoorKey / heads-only | 14.6 ± 6.5 | 0.00 ± 0.00 | −1.04 ± 1.04 | +0.00120 ± 0.00013 | +0.0019 ± 0.0014 |
| DoorKey / full | 51.0 ± 1.8 | −1.39 ± 0.80 | +6.42 ± 1.20 | +0.00082 ± 0.00060 | +0.0275 ± 0.0084 |
| Empty / frozen | 85.4 ± 25.3 | 0.00 ± 0.00 | −2.43 ± 4.21 | 0.00000 ± 0.00000 | 0.0000 ± 0.0000 |
| Empty / heads-only | 100.0 ± 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | −0.00450 ± 0.00196 | +0.0032 ± 0.0050 |
| Empty / full | 100.0 ± 0.0 | −0.17 ± 0.30 | +0.17 ± 0.30 | −0.00440 ± 0.00043 | +0.0148 ± 0.0061 |

**Table 1.** Final success is the last S11 evaluation. Paired success contrasts and probe deltas are averaged over six cycles within each seed, then summarized across three seeds as mean ± sample SD. Success effects are percentage points. The frozen model has zero model and probe change by construction.

On the original DoorKey panel, all three seed averages show lower success immediately after the model swap and higher success when the updated actor is deployed on the refreshed model. The actor gain also appears when deploying the same updated actor on the old model. The differential deployment gain was +1.74 ± 4.43 points. The original crossover estimates deployment compatibility. The matched-replay follow-up compares two separately trained actors.

### 5.3 Prediction error versus control performance

The directional prediction of lower one-step balanced reward MAE and lower fixed-actor success was not supported. The one-step ΔMAE was positive in each seed (+0.00087, +0.00139, +0.00020), while S10 − S00 was negative in each seed. Only 3 of 18 refresh-cycle pairs showed both changes decreasing. Figure 4 shows all three seed means in the higher-error/lower-success quadrant. Because these are historical runs with the critic defect, they describe this implementation rather than a general RSSM-refresh effect.

![Reward-prediction error before and after refresh in DoorKey full-refresh runs.](../artifacts/2026-12-10_full/report/fig2_prediction_error.png)

**Figure 2.** Event-balanced reward MAE at three rollout depths across the six refresh cycles, averaged over the three DoorKey seeds; error bars show standard error across seeds. The one- and five-step changes are small; fifteen-step error increases substantially after refresh.

At depth 15, the mean within-seed balanced-MAE increase was 0.0275 ± 0.0084, versus +0.00070 ± 0.00085 at depth 5. Class-wise analysis shows why a pooled score is incomplete: zero-endpoint MAE fell at all three depths for all three seeds; positive-endpoint MAE generally rose at depths 1 and 15, with one small seed-2 decrease at depth 5. On all 576 positive endpoints, one-step reward predictions were above target both before and after refresh; mean signed prediction error rose from +0.17900 to +0.18074. This scripted, balanced diagnostic is not an unbiased measure under the actor's complete state-action distribution. Also, deeper probes have less true-observation context as well as longer modal-prior rollouts.

On 64 fixed scripted histories, the old actor’s action-distribution shift after full DoorKey refresh was small but nonzero (mean Jensen–Shannon divergence 0.00153 ± 0.00065 nats); heads-only produced exactly zero. The support is not policy-weighted, and action divergence alone does not establish mediation of the closed-loop result.

![Action-distribution shift after model refresh.](../artifacts/2026-12-10_full/report/fig3_policy_shift.png)

**Figure 3.** Old-actor action-distribution shift on common observed histories; error bars show standard error across seeds. Readout-only changes leave the distribution unchanged; full refresh induces a small nonzero shift.

![Paired prediction-error and fixed-actor success changes by seed.](../artifacts/2026-12-10_full/report/fig4_joint_effect.png)

**Figure 4.** DoorKey full-refresh seed-level means. The hypothesized joint decrease would lie in the lower-left quadrant. Instead, each seed has higher one-step error and lower fixed-actor success after refresh.

### 5.4 Controls and illustrative episode

The random and shortest-path controls delimit task difficulty but should not be treated as matched learning baselines. DoorKey is far from random performance after warm-up; its shortest-path oracle solves all held-out levels in about 12.2 actions on average. Empty is particularly easy for the warm-started policy, matching its 100% initial success and leaving almost no room for gain.

Figure 5 shows the first success-discordant held-out DoorKey episode selected by a deterministic seed/cycle/panel ordering. On level 226, seed 0, cycle 1, the fixed old actor failed after 64 steps under S00 but succeeded in 32 steps under S10. This example illustrates heterogeneity and is not representative evidence by itself.

![First success-discordant fixed-actor episode for old versus refreshed world model.](../artifacts/2026-12-10_full/report/fig5_qualitative_pair.png)

**Figure 5.** The same test-panel start under the old model (top) and refreshed model (bottom), with the old actor fixed. Titles show each row's action count; four frames are sampled at approximately equal fractions of that row's trajectory. This single example does not establish unseen-map generalization or the mean model-only effect.

### 5.5 Post-study sensitivity checks

The unused-configuration re-evaluation changes the model-only estimate on the original panel. Across the six historical checkpoints and three training seeds, \(S_{10}-S_{00}\) averaged +1.20 ± 2.37 percentage points on the 44 additional test configurations (88 episodes per cell), compared with −1.39 ± 0.80 points on the original 32-start panel. The actor-update contrast \(S_{11}-S_{10}\) on the additional configurations was +4.04 ± 2.69 points. The sign change across panels warns against treating the original panel as a stable estimate of test performance. The additional configurations remain in the fixed test catalog, whose static layouts overlap training; the six checkpoints per seed are repeated observations, not independent replications.

The corrected-loss, matched-replay run starts three fresh DoorKey agents in PyTorch 2.13.0+cu132. On the original 32-start panel, the one-cycle fixed-actor model-swap effect was +5.21 ± 6.51 points. When actor-training history was varied while holding the deployment model fixed, the actor trained under \(M_1\) versus the actor trained under \(M_0\) changed success by +4.17 ± 12.63 points under \(M_1\), and +18.75 ± 11.27 points under \(M_0\). The corresponding actor-training contrasts on the additional 88-episode panel were +11.74 ± 6.56 points under \(M_1\) and +9.09 ± 7.95 points under \(M_0\). All values are mean ± sample SD across three seed-level effects; Figure 6 shows each seed.

| Follow-up / panel | Contrast | Success change (pp, mean ± sample SD) |
|---|---|---:|
| Historical checkpoints / additional 44 configurations | Fixed actor, \(S_{10}-S_{00}\) | +1.20 ± 2.37 |
| Historical checkpoints / additional 44 configurations | Actor update under \(M_1\), \(S_{11}-S_{10}\) | +4.04 ± 2.69 |
| Corrected matched replay / original 32 starts | Fixed actor, \(M_1\pi_0-M_0\pi_0\) | +5.21 ± 6.51 |
| Corrected matched replay / original 32 starts | \(M_1\) deployment: \(\pi_{M_1}-\pi_{M_0}\) | +4.17 ± 12.63 |
| Corrected matched replay / original 32 starts | \(M_0\) deployment: \(\pi_{M_1}-\pi_{M_0}\) | +18.75 ± 11.27 |
| Corrected matched replay / additional 44 configurations | Fixed actor, \(M_1\pi_0-M_0\pi_0\) | +5.68 ± 3.94 |
| Corrected matched replay / additional 44 configurations | \(M_1\) deployment: \(\pi_{M_1}-\pi_{M_0}\) | +11.74 ± 6.56 |
| Corrected matched replay / additional 44 configurations | \(M_0\) deployment: \(\pi_{M_1}-\pi_{M_0}\) | +9.09 ± 7.95 |

**Table 2.** Follow-up success contrasts, averaged within seed before computing mean ± sample SD across three seeds. Here \(\pi_{M_0}\) and \(\pi_{M_1}\) are actors trained for the same number of steps on the same real replay with the old and refreshed model, respectively. The additional-configuration panel uses two shared action-noise draws for each of 44 test configurations. The three seed labels are reused from the historical study, and the corrected run changes critic weighting and training coverage together; do not pool the studies or attribute their difference to the critic correction alone.

Native-return contrasts broadly followed the success contrasts but remained variable. On the historical additional-configuration panel, the model-swap and actor-update changes were +0.01311 ± 0.01510 and +0.01737 ± 0.01567. In the corrected run, the model-swap changes were +0.00711 ± 0.01506 on the original panel and +0.02294 ± 0.01175 on the additional panel; the actor-training contrasts under fixed M₁ were +0.04606 ± 0.05579 and +0.05595 ± 0.04388, respectively, and under fixed M₀ were +0.10151 ± 0.04995 and +0.04675 ± 0.02286. These descriptive return estimates share the same three-seed limitation.

On the corrected run's fixed reward probe, the one-step balanced-MAE change was +0.00175 ± 0.00310 and the 15-step change was +0.00225 ± 0.00715. This one-cycle comparison does not establish that prediction error mediates the policy effects. The raw episode records, seed summaries, and validation output are archived with the repository.

![Seed-level historical and corrected follow-up contrasts.](../artifacts/2026-12-10_review-v2/review-v2-torch213/figures/fig6_followup_sensitivity.png)

**Figure 6.** Model-swap and fixed-deployment actor-training contrasts by seed and evaluation panel. Colored points show individual seed effects; black bars show the mean ± sample SD across three seeds.

## 6. Failure Analysis and Limitations

**The primary prediction failed, and the historical training objective was defective.** The predicted one-step error and fixed-actor success reductions did not co-occur: error rose in all seed means, and only 3/18 cycle pairs showed both reductions. The model-swap success effect is small compared with the variation across seeds. The critic's historical N × N broadcast is a further confound: it changed critic weighting and could alter joint gradient clipping of the actor. The historical table is therefore a code-audited diagnostic, not a clean estimate for an intended corrected Dreamer implementation. The matched-replay follow-up addresses one cycle under corrected weighting but does not retroactively repair the six-cycle runs.

**Demonstration-assisted initialization changes the interpretation.** The expert collector uses privileged environment state and shortest-path search. This design creates a policy for the crossover but means we study continued updates after a scripted warm start rather than autonomous discovery. The small DoorKey success values also show that 16,000 warm-up actions and the compact network did not solve the task reliably.

The initial actor is behavior-cloned only on shortest-path expert replay. Subsequent actor–critic updates use a 50% expert / 25% perturbed-expert / 25% random warm replay mixture plus online replay. As the deployed policy moves away from scripted paths, frozen and readout-only models can face state distributions they were not trained to represent. This is a plausible distribution-shift explanation, not a tested mediator; the experiment did not log policy-weighted prediction error or intervene on state coverage.

**The secondary task is ceiling-limited.** Empty began at 100% success after initialization and remained there for full refresh. Its apparent lack of treatment effect cannot be generalized to tasks with greater exploration demands or sparse temporal dependencies. Frozen Empty degradation is driven by one seed and requires replication.

For Empty/frozen seed 0, success fell from 100% to 56.25% across six cycles while logged aggregate imagination loss decreased monotonically from 2.004 to 1.341. DoorKey/full aggregate world loss also fell from 7.690 in cycle 1 to 6.568 in cycle 6 while fixed-probe 15-step error rose across checkpoints. These losses combine actor/critic or multiple world-model terms and use changing replay distributions. They rule out a simple loss-spike explanation but do not identify the cause; entropy, advantage quantiles, gradient-clipping rates, and online reward density were not logged.

**The sample is small and repeated.** There are only three training seeds. The 32 held-out episodes per cell are repeated at each checkpoint, not independent model-training runs. We report seed-level mean ± SD and no significance tests. The cycle-level paired design improves diagnostic precision for these checkpoints but does not compensate for limited seed diversity.

The DoorKey panel holds out start configurations but not static maps: all 32 test layouts occur in the training catalog. Empty has only nine unique test reset configurations among 32 slots. The paired outcome-flip count also depends on shared action-noise draws; a diverged pair is not a controlled common-history action comparison. Neither this panel nor three seeds supports a claim about map-level generalization or robust transfer.

**The reward probe is narrow.** It balances one goal endpoint and one zero-reward endpoint per fixed held-out start, and rolls the prior using modal stochastic states. It does not measure reconstruction, latent calibration, state-transition accuracy, predictive uncertainty, or policy-weighted error. Horizon comparisons also change the observed-prefix length. At inference the code uses modal posterior states, while policy updates use sampled posterior states. We did not ablate this mismatch, quantify the return-normalizer scale, or log per-loss world-model components; consequently neither the normalizer's effective scale nor the cause of observed behavior changes is established.

The code also increments the slow-target counter only when its update condition is true, which would prevent scheduled updates for intervals above one. This experiment fixes that interval at one, so the target updates every actor–critic step; the interval defect is dormant and does not explain the reported results.

**The corrected follow-up is a narrow sensitivity analysis.** It uses one update cycle and three reused seed labels, not the original six-cycle schedule. New agents were trained under PyTorch 2.13.0+cu132, while the historical agents used 2.5.0+cu124. The follow-up changes runtime, critic weighting, and cycle coverage together; it checks the corrected-loss workflow but cannot isolate the causal effect of the critic correction. Updated model/actor checkpoints and binary replay buffers are not in the Git artifact. A stronger study should repeat the corrected schedule at multiple checkpoints with independently drawn seeds, a non-ceiling task, disjoint map-level evaluation, multiple action draws, and a predeclared mediation intervention.

**Artifact scope.** The repository retains source, per-cycle metrics, evaluation episodes, probes, manifests, digests, controls, plots, and hashes of the follow-up's warm-up checkpoint and replay files. Large model checkpoints and binary replay archives were excluded, so exact checkpoint restoration from Git alone is unavailable. The follow-up validation was run before those binary files were excluded from the shareable archive.

## 7. Conclusion

This small visual-control study reports a code-specific paired diagnostic of RSSM refresh and actor updating. In the historical DoorKey matrix, the original 32-start panel showed a small fixed-actor success decrease while event-balanced reward MAE rose; the additional test configurations changed the sign of the model-swap estimate. Actor updating had a positive same-cycle contrast in both historical panels. A source audit found a per-state critic-weighting defect, and the one-cycle corrected-loss follow-up has high seed variability. Empty was ceiling-limited.

The experiment does not establish that a particular prediction metric mediates policy response, nor that actor retraining generally rescues model refresh. It shows that model-only deployment, actor updating, reward probes, and native control outcomes are distinct measurements in this implementation. Broader claims require a larger, independently seeded study on non-ceiling tasks and held-out maps.

## References

[1] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. “Dream to Control: Learning Behaviors by Latent Imagination.” International Conference on Learning Representations (ICLR), 2020. [arXiv:1912.01603](https://arxiv.org/abs/1912.01603).

[2] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. “Mastering Diverse Control Tasks through World Models.” Nature, 640:647–653, 2025. [doi:10.1038/s41586-025-08744-2](https://doi.org/10.1038/s41586-025-08744-2).

[3] Maxime Chevalier-Boisvert et al. “Minigrid & Miniworld: Modular & Customizable Reinforcement Learning Environments for Goal-Oriented Tasks.” Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track, 2023. [doi:10.52202/075280-3209](https://doi.org/10.52202/075280-3209).

[4] Haoxi Li et al. “Vision-Language Agents Can Learn in Their Own Latent Worlds.” arXiv:2610.36925v1, 2026. Preprint. [arXiv](https://arxiv.org/abs/2610.36925v1).

[5] Gurp Nijjer. “The World Model Remembers, the Actor Forgets: Dream Rehearsal for Continual Model-Based RL.” arXiv:2607.19749v1, 2026. Preprint. [arXiv](https://arxiv.org/abs/2607.19749v1).

[6] Shashank Gupta and Pilhwa Lee. “Density-Guided Bootstrap Boundaries for Latent World-Model Reinforcement Learning.” arXiv:2610.41022v2, 2026. Preprint. [arXiv](https://arxiv.org/abs/2610.41022v2).

[7] Matt Barker. PyTorch DreamerV3 implementation, commit d926eec3b015f1d3e27925711e24413824f5cf2b. [GitHub](https://github.com/m-barker/dreamerv3-pytorch/commit/d926eec3b015f1d3e27925711e24413824f5cf2b).


[8] Nathan Lambert, Brandon Amos, Omry Yadan, and Roberto Calandra. “Objective Mismatch in Model-based Reinforcement Learning.” Proceedings of the 2nd Conference on Learning for Dynamics and Control, Proceedings of Machine Learning Research 120, 2020, pp. 761–770. [PMLR](https://proceedings.mlr.press/v120/lambert20a.html).

[9] Amir-Massoud Farahmand, André Barreto, and Daniel Nikovski. “Value-Aware Loss Function for Model-based Reinforcement Learning.” Proceedings of the 20th International Conference on Artificial Intelligence and Statistics, Proceedings of Machine Learning Research 54, 2017, pp. 1486–1494. [PMLR](https://proceedings.mlr.press/v54/farahmand17a.html).

[10] Michael Janner, Justin Fu, Marvin Zhang, and Sergey Levine. “When to Trust Your Model: Model-Based Policy Optimization.” Advances in Neural Information Processing Systems 32, 2019. [NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html).

[11] Maximilian Igl, Gregory Farquhar, Jelena Luketina, Wendelin Böhmer, and Shimon Whiteson. “Transient Non-Stationarity and Generalisation in Deep Reinforcement Learning.” International Conference on Learning Representations, 2021. [OpenReview](https://openreview.net/forum?id=Qun8fv4qSby).

[12] Evgenii Nikishin, Max Schwarzer, Pierluca D’Oro, Pierre-Luc Bacon, and Aaron Courville. “The Primacy Bias in Deep Reinforcement Learning.” Proceedings of the 39th International Conference on Machine Learning, Proceedings of Machine Learning Research 162, 2022, pp. 16828–16847. [PMLR](https://proceedings.mlr.press/v162/nikishin22a.html).

[13] Clare Lyle, Zeyu Zheng, Evgenii Nikishin, Bernardo Avila Pires, Razvan Pascanu, and Will Dabney. “Understanding Plasticity in Neural Networks.” Proceedings of the 40th International Conference on Machine Learning, Proceedings of Machine Learning Research 202, 2023, pp. 23190–23211. [PMLR](https://proceedings.mlr.press/v202/lyle23b.html).

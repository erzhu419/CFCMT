# **Tier-2 Senior Analytical Review — CFCMT-LQ v3**

Pre-confirmation: conditional hold

Stage-0 / DEV milestone: technically promising

**My recommendation: do not launch the virgin confirmation matrix exactly as currently specified. Make a small number of targeted methodological changes first. Do not redesign the architecture or discard the existing DEV results.**

The central discovery is scientifically interesting and potentially publishable in *IEEE Transactions on Intelligent Transportation Systems* or *Transportation Research Part C*. More importantly, v3 appears to have found a plausible mechanism behind the catastrophic v2 failure, rather than simply finding another set of hyperparameters that happens to work.

However, there are three different claims that must not be conflated:

1. Static-geometry deconfounding improves cross-domain latent-state transfer.
2. Causal mechanism factoring improves estimation and closed-loop control beyond ordinary feature engineering.
3. Coupling the transferred estimator with analytical pressure control produces robust cross-city traffic improvements.

Your current experiments provide encouraging evidence for all three, but they do not yet isolate all three independently.

I reviewed the four supplied documents, including the Stage-0 diagnostics, the 252-cell DEV report, the architecture handoff and the experimental roadmap.

**Scope limitation:** This is a document-grounded scientific and methodological audit of the reported frozen commit `bd59833e`. The supplied materials do not contain the actual source-code diff, implementation files, raw trajectories or complete statistical-analysis scripts. Therefore, I cannot honestly certify implementation-level correctness, OOF leakage absence, or that the reported commit itself passes an independent code audit.

## **1. Core theoretical and scientific contribution**

### **1.1 My assessment: the contribution is stronger than a conventional transfer-learning paper**

The most interesting part is not the use of three prediction heads.

It is the identification of a specific failure mechanism in cross-city traffic-state estimation:

**The v2 failure mechanism**

**Static road geometry**

Lane length, speed limit, capacity, free-flow travel time

**Source-domain fingerprint**

Tree partitions learn city-specific geometry signatures

**Spurious target-domain residual**

A drained green lane receives a large positive halted-queue estimate

**Green-phase lock-in**

Incorrect pressure ranking → fewer switches → prolonged ineffective green allocation

**The v3 intervention**

**Analytical geometry deconfounding**

Geometry enters through physical anchors, bounds and dimensionless ratios

**Causal mechanism-specific residual learning**

M1a halted · M1b moving · M2 downstream occupancy

**Control-consistent adaptation**

Red-gated EB calibration + 5% OOF admission threshold

**Analytical MP / SAGP**

Physical state constraints and analytical control structure

The single-feature swap is particularly compelling.

Changing LA's lane-length input from 47.3 m to 800 m reduced the spurious halted residual from +3.039 to -0.049. That is a change of -3.088 vehicles in the predicted residual.

This is unusually useful forensic evidence because it identifies a concrete pathway through which domain identification contaminates the learned estimator.
01_v3_dev_pilot_handoff.md

But there is an important distinction:

**You have demonstrated a strong empirical domain-fingerprinting mechanism, not yet proven that static geometry is universally a spurious variable.**

Geometry is genuinely causal in traffic flow. Lane length affects storage, travel time and capacity. The scientific claim must therefore be:

> Raw static geometry can become a domain-identifying shortcut when directly exposed to flexible residual learners, whereas physically structured geometry representations can preserve its causal information while reducing domain-specific shortcut learning.

That is considerably more defensible than claiming that geometry should not be learned.

### **1.2 What is genuinely novel?**

I would frame the contribution around three connected innovations.

| Component | Scientific contribution | Current evidence |
| --- | --- | --- |
| Geometry deconfounding | Separating physical geometry from domain-identifying residual features | Strong forensic DEV evidence |
| Causal mechanism factoring | Learning distinct latent residuals for halted, moving and downstream states | Promising, but needs matched ablation |
| Control-consistent adaptation | Restricting adaptation to physically relevant observations and protecting the zero-shot prior | Strong motivation, incomplete independent confirmation |

The combination matters more than any individual component.

A generic HGB predictor plus Max-Pressure is not a sufficiently distinctive contribution.

A physics-informed, mechanism-factored, cross-city latent-state estimator with an analytical control interface is a much stronger proposition.

### **1.3 The theorem I would formalize**

I recommend one principal theorem, supported by two propositions.

**Theorem 1 — Safety-preserving analytical control under bounded latent-state estimation error**

Let the true lane state be $x_t$, and let the estimator produce $\hat{x}_t$, with

$$
\|\hat{x}_t-x_t\| \leq \epsilon_t.
$$

Suppose the analytical controller uses a pressure function

$$
P_a(x_t)
$$

and selects

$$
a_t=\arg\max_{a\in\mathcal A}P_a(\hat{x}_t).
$$

If the pressure function is Lipschitz continuous with constant $L_P$, then

$$
|P_a(\hat{x}_t)-P_a(x_t)|
\leq L_P\epsilon_t.
$$

Consequently, the estimated pressure difference between two actions differs from the true pressure difference by at most

$$
2L_P\epsilon_t.
$$

Thus, if the true best action has pressure margin

$$
P_{a^*}(x_t)-P_b(x_t)>2L_P\epsilon_t
$$

for every competing action $b$, the estimated controller selects the same action as the true-state controller.

This is useful because it connects estimation accuracy to control relevance.

But be careful: **this theorem does not prove closed-loop Lyapunov stability.**

For that, you must separately establish that the estimated controller preserves the relevant Lyapunov drift condition, possibly with an additive estimation-error term:

$$
\mathbb E[\Delta V_t\mid x_t]
\leq -\eta + C\epsilon_t
$$

outside an appropriate bounded region.

If the error term is sufficiently small, the result may establish practical stability or boundedness, not necessarily the original exact Max-Pressure stability guarantee.

That distinction is critical for a theory referee.

**Proposition 1 — Geometry-mediated domain shortcut**

For a residual learner $f(X,G)$, demonstrate that the conditional prediction error on unseen domains increases when raw geometry $G$ identifies source-domain partitions that do not preserve the target conditional relationship.

Then establish the conditions under which replacing raw $G$ with physically meaningful anchors and ratios reduces this error.

Do not claim this as a universal theorem without explicit distributional assumptions.

**Proposition 2 — Safe empirical-Bayes admission**

Let $\theta_0$ denote the zero-shot estimator and $\hat{\theta}$ the adapted estimator. The 5% OOF rule should be formalized as a model-selection gate:

$$
\theta_{\mathrm{deploy}} =
\begin{cases}
\hat{\theta}, & \widehat{\Delta}_{\mathrm{OOF}}\geq 0.05,\\
\theta_0, & \text{otherwise}.
\end{cases}
$$

This guarantees fallback to the prior when the measured admission condition fails.

It does **not** guarantee that the selected estimator has lower true generalization risk. The latter requires an independent validation argument or a statistical bound accounting for the OOF selection procedure.

This is an important wording distinction for the paper.

## **2. Ablation fairness and kill-arguments**

### **2.1 Deconfounded Dense-H2O-LQ: yes, add it before confirmation**

P1 — Strong recommendation

This is the most important missing ablation.

Your current comparison is:

| Model | Raw geometry | Mechanism factoring | Purpose |
| --- | --- | --- | --- |
| Dense-H2O-LQ | Yes | No | Monolithic estimator |
| CFCMT-LQ | No, except physics channels | Yes | Proposed estimator |
| Target-Only-LQ | No, except physics channels | Yes | Target-only learning |
| Source-Placebo-LQ | No, except physics channels | Yes | Source-label placebo |

The problem is that CFCMT-LQ versus Dense-H2O-LQ changes two things simultaneously:

1. Whether static geometry is directly available to the learned residual predictor.
2. Whether the learned residuals are factored into M1a, M1b and M2.

Consequently, the LA difference of approximately 320 seconds cannot be attributed exclusively to causal mechanism factoring.

A hostile reviewer will ask:

> Is the improvement actually caused by the proposed causal decomposition, or did the authors simply remove five harmful features from the tree?

That is a legitimate objection.

**I recommend a fifth model:**`Deconfounded-Dense-H2O-LQ`**.**

Its contract should be:

- Remove `lane_length_m`, `speed_limit_mps`, `lane_cap`, `freeflow_tt`, `down_lane_length` from the learned features.
- Preserve unfactored dense residual learning.
- Preserve the same physical anchors and sandwich projection.
- Preserve the same training observations, target definitions, model capacity and tuning budget.
- Preserve the same deployment observation restrictions.
- Preserve the same analytical control law.

Do not let this baseline receive less training data or a weaker estimator simply because it is an ablation.

The resulting experiment becomes:

**Factorial identification of the two architectural interventions**

**A. Dense**

Geometry included

Unfactored residuals

**B. Deconfounded Dense**

Geometry removed

Unfactored residuals

**C. CFCMT-LQ**

Geometry deconfounded

Factored M1a/M1b/M2

**D. Physics-only**

Reference

No learned residuals

A versus B isolates the effect of raw geometry removal within dense learning. B versus C tests the additional value of mechanism factoring. D anchors the overall benefit of learning.

One qualification: this is a near-factorial ablation, not a complete 2×2 factorial design, because you do not yet have a geometry-inclusive factored variant. That is acceptable for the central comparison, provided you describe the estimands correctly.

**My decision:** add the deconfounded dense arm to DEV first. It does not need a separate hyperparameter search. Use the already frozen configuration and matched training budget.

If it performs similarly to CFCMT-LQ, your causal-factoring claim needs revision. If CFCMT-LQ still wins, your contribution becomes substantially stronger.

### **2.2 LA: the most important statistical vulnerability**

Let's examine the actual results.

LA · la_1x4 · mean waiting time · seconds · DEV seeds 7077 and 8087

| Controller | Waiting | Difference vs CFCMT-LQ B0 MP |
| --- | --- | --- |
| Source-Placebo SAGP | 239.12 | -16.89 |
| Cons-SAGP | 249.88 | -6.13 |
| Cons-MP | 254.91 | -1.10 |
| **CFCMT-LQ B0 MP** | **256.01** | Reference |
| CFCMT-LQ B0 SAGP | 257.64 | +1.63 |
| Cons-GP | 282.14 | +26.13 |

The LA results are not evidence of failure.

But they are evidence that the overall three-city result is driven by heterogeneous city responses.

The model is clearly valuable in Jinan and Salt Lake City. LA is different: it has already received a strong analytical improvement from Max-Pressure/SAGP, and the remaining headroom for latent-state learning is smaller.

There are three specific risks.

**Risk A: The learned estimator may not improve LA control decisions.**

Offline RMSE improves:

$$
4.631 \rightarrow 3.560
$$

Yet closed-loop waiting is:

$$
282.14 \rightarrow 256.01.
$$

That is a positive result against Cons-GP.

However, LA's Dense-H2O-LQ has slightly better offline RMSE:

$$
3.527 < 3.560
$$

while its closed-loop waiting deteriorates to 576.18 seconds.

This is actually an interesting scientific observation: prediction error alone does not determine closed-loop control quality.

I would explicitly investigate whether the CFCMT-LQ improvement comes from better pressure ranking, reduced false halted-queue estimates, or both.

**Risk B: Source-Placebo is unusually competitive in LA.**

The placebo SAGP obtains 239.12 seconds, substantially better than CFCMT-LQ SAGP at 257.64 seconds.

That result cannot be dismissed merely because placebo loses elsewhere.

It suggests that LA's improvement may be largely explained by the analytical control law, rather than by correctly transferred source-domain knowledge.

The important comparison is not only:

$$
\text{CFCMT-LQ versus Cons-GP}.
$$

It is also:

$$
\text{CFCMT-LQ versus Source-Placebo-LQ}
$$

under identical control laws.

Your existing three-city comparison shows CFCMT-LQ B0 SAGP beating placebo by 1.69 seconds in equal-weight waiting and 13.31 veh-hours. But the waiting confidence interval includes zero.
v3_pilot_dev_version_report.md

That is not yet strong evidence that meaningful source knowledge is responsible for the improvement.

**Risk C: The two-seed DEV sample is insufficient for LA-specific conclusions.**

My recommendation:

Recommended
 **Pre-register 20 virgin LA seeds.**

Keep the other city scenarios at 10 seeds initially if compute is constrained.

But do not use an observed significance result after 10 seeds to decide whether to run another 10.

Instead, specify the 20-seed LA sample before launching, or use a formally specified blinded sample-size reassessment based only on pooled variance, without examining treatment-effect differences.

The primary LA analysis should use:

- Paired seed-level comparisons.
- A pre-specified practically meaningful non-inferiority margin.
- Confidence intervals.
- Completion ratio and collision safety as separate outcomes.
- A comparison against Cons-MP, Cons-SAGP and Source-Placebo under matched laws.

I would not require CFCMT-LQ to beat every analytical law in every city to claim a successful transfer method. But I would require it not to cause a practically meaningful regression in LA.

### **2.3 Why Target-Only-LQ collapses despite using deconfounded features**

This is a very important observation.

The reported results:

| Model | LA wait | Jinan wait | Salt Lake wait |
| --- | --- | --- | --- |
| CFCMT-LQ B0 MP | 256.01 | 125.21 | 22.14 |
| Target-Only FS30m MP | 1459.93 | 142.73 | 26.34 |

The target-only model inherits the factored estimator, so it already benefits from the geometry-deconfounded representation. Yet it catastrophically collapses on LA.
01_v3_dev_pilot_handoff.md

This tells us something important:

**Removing domain fingerprints is not sufficient to guarantee transfer stability.**

My leading explanation is a combination of:

1. **Temporal distribution shift:** The first 30 minutes of LA traffic do not adequately represent later traffic regimes.
2. **Insufficient target support:** The adaptation window does not contain enough examples of the relevant queue-state combinations.
3. **Loss of source prior:** Target-only fitting has no reliable cross-domain mechanism prior to stabilize the extrapolation.
4. **Feedback amplification:** A small state-estimation error changes phase selection, which changes subsequent queue observations and can amplify the original error.

The fourth mechanism is especially important. A predictor that is merely inaccurate offline may become catastrophically inaccurate inside a closed-loop system.

This is a classic estimator-controller interaction.

However, I would not claim that the current experiment proves all four explanations. They are hypotheses requiring targeted diagnostics.

**Is Target-Only-LQ a fair baseline?**

Yes, conceptually. It answers a useful question:

> Can the target city independently learn a transferable latent-state estimator from the same limited adaptation budget, without multi-source prior knowledge?

But the fairness contract must be checked.

It should have the same:

- Feature representation.
- Target labels and adaptation duration.
- Prediction targets.
- Physical anchors and bounds.
- Control law.
- Hyperparameter-selection budget.
- OOF procedure where applicable.

It must not be artificially handicapped by using a weaker fitting or tuning procedure.

I would keep it as a legitimate baseline, not remove it because it performs poorly.

I would also report its failure as a meaningful finding: deconfounding addresses shortcut learning, while source-informed regularization addresses limited-data adaptation instability.

These are two different problems.

## **3. Pre-registered primary headline arm**

### **3.1 My recommendation: make zero-shot MP the primary headline**

Primary recommendation

I would select:

`cfcmt_lq_b0_mp`**— zero-shot CFCMT-LQ with pure analytical Max-Pressure.**

And use:

`cfcmt_lq_b0_sagp`**— zero-shot CFCMT-LQ with SAGP — as the secondary control-law experiment.**

Few-shot variants should be secondary adaptation experiments.

Why?

Your strongest scientific claim is cross-city transfer without target-city training or control-law tuning.

The zero-shot MP arm has three advantages:

1. It requires no target adaptation.
2. It uses the original analytical Max-Pressure law without the additional down-queue hyperparameter.
3. It isolates the contribution of the transferred latent-state estimator more cleanly.

SAGP is valuable, but the additional down-queue weighting introduces another potential source of improvement.

If the paper's headline result is the 133.75-second three-city waiting time, a reviewer could reasonably ask whether the improvement comes from the estimator or from the modified control law.

You should not make that ambiguity central to the paper.

### **3.2 Proposed hierarchy**

| Role | Arm | Interpretation |
| --- | --- | --- |
| Primary | `cfcmt_lq_b0_mp` | Zero-shot causal transfer + original MP |
| Secondary | `cfcmt_lq_b0_sagp` | Zero-shot causal transfer + SAGP |
| Secondary | `cfcmt_lq_fs30m_mp` | Short-window adaptation |
| Secondary | `cfcmt_lq_fs60m_sagp` | Best overall DEV configuration |
| Sensitivity | `cfcmt_lq_fs30m_sagp` | Adaptation/control interaction |

Do not choose the primary arm based on whichever obtains the smallest virgin-test mean.

Freeze the hierarchy now.

### **3.3 Why not make FS60m-SAGP primary?**

Its DEV results are impressive:

3-city waiting

# **133.75 s**

Lowest reported learned-model result

System vehicle-hours

# **460.86**

Lowest reported learned-model result

But FS60m-SAGP combines two interventions:

- Few-shot empirical-Bayes adaptation.
- Spillback-aware control weighting.

Its result is scientifically valuable, but it is not the cleanest test of the central transfer contribution.

I would position it as the strongest practical operating configuration, not the primary theoretical headline.

### **3.4 One issue with the proposed 21-policy matrix**

The current matrix needs an explicit primary endpoint hierarchy.

I recommend:

**Primary endpoint**

Three-city equal-weight mean waiting time, with the aggregation rule frozen before testing.

**Key secondary endpoint**

System vehicle-hours.

**Safety endpoints**

- Completion ratio.
- Collision count.
- Zero-collapse rate.
- All-red clearance and controller safety invariants.

**Mechanism endpoints**

- M1a halted RMSE.
- M1b moving RMSE.
- M2 downstream occupancy RMSE.
- Pressure-ranking agreement.
- Green-phase lock-in frequency.

Do not select a winning model by comparing every metric after the experiment.

The multiplicity family must also be specified. For example, distinguish the primary confirmatory comparison from secondary pairwise comparisons and the penetration sensitivity analysis.

## **4. Virgin confirmation protocol: what needs changing**

### **4.1 The biggest statistical problem: the DEV confidence intervals**

I want to draw attention to something that could become a serious reviewer objection.

Your DEV report calls its analysis a paired three-city block sign-flip audit. It reports confidence intervals such as:

$$
-15.48\;[-19.83,-11.14]
$$

for CFCMT-LQ B0 MP versus Cons-GP waiting time. It also reports Holm-adjusted p-values of 1 or 0.875 across many comparisons.
v3_pilot_dev_version_report.md

With only two DEV seeds, these figures must not be interpreted as conventional evidence of independent-seed statistical significance.

The crucial question is the unit of inference.

You have multiple scenarios, cities, lanes and epochs. But those are not automatically independent experimental replications.

For confirmation, the correct structure should be:

$$
D_s =
Y_{\mathrm{CFCMT},s}
-
Y_{\mathrm{baseline},s}
$$

where $s$ is an independent traffic simulation seed, and $Y_s$ is calculated using your frozen scenario aggregation rule.

Then:

$$
\bar D = \frac{1}{n}\sum_{s=1}^n D_s.
$$

Use paired inference across independent seeds.

If the same seed generates multiple scenarios, preserve the scenario structure within the seed-level cluster. Do not count those scenarios as independent seed replications.

I would use:

- Paired seed-level bootstrap confidence intervals.
- A paired permutation/sign-flip test where its exchangeability assumptions are defensible.
- Holm correction for the pre-specified secondary comparison family.
- Explicit reporting of effect sizes and confidence intervals.

For 10 seeds, an exact two-sided sign-flip test has limited resolution and power. It is not a substitute for a proper power analysis.

**This is a P0 because the confirmatory statistical protocol must be frozen before the first virgin result is inspected.**

### **4.2 The 20-seed LA decision**

My preferred allocation:

| Domain | Virgin seeds | Reason |
| --- | --- | --- |
| LA | 20 | Highest methodological uncertainty |
| Jinan | 10 | Three related demand regimes |
| Salt Lake City | 10 | Two different arterial regimes |

This is a minimum sensible design, not a guarantee of sufficient power.

The LA-specific extension is particularly justified because the two-seed pilot shows that the transferred estimator has only a small advantage over the analytical MP/SAGP alternatives there.

Do not use the LA extension to rescue a statistically unfavorable result after observing the first 10 seeds. Freeze 20 in advance.

### **4.3 Three independent adaptation draws**

The proposed draws are:

- Draw 0: 771201 / 771202
- Draw 1: 771203 / 771204
- Draw 2: 771205 / 771206

I support this design.

But the experimental unit must be correctly defined.

The three adaptation draws are not three additional independent virgin traffic seeds.

They measure variability in adaptation data and calibration.

I recommend a nested design:

$$
Y_{s,d}
=
f(\text{test seed }s,\text{adaptation draw }d).
$$

Report:

1. Mean performance across adaptation draws.
2. Between-draw variance.
3. Worst-draw performance.
4. Number of collapse events.
5. Performance relative to the B0 zero-shot prior.

Do not treat $10\times3=30$ observations as 30 independent replications.

For a zero-collapse claim, three draws are also limited evidence. Zero observed collapses in three trials does not establish a low underlying collapse probability. Report the actual event count and uncertainty rather than claiming a universal guarantee.

### **4.4 Penetration curve: important experimental controls**

The proposed penetration levels are appropriate:

$$
p_{\mathrm{CV}}\in
\{0.05,0.10,0.20,0.50,1.00\}.
$$

However, I would impose four additional requirements.

**A. Nested CV sampling**

Where possible, construct nested samples so that the 5% CV sample is contained in the 10% sample, which is contained in the 20% sample, and so on.

Otherwise, differences across penetration levels combine information-density effects with different random vehicle selections.

**B. Common random numbers**

Preserve the same underlying traffic demand, arrivals and simulation seeds across penetration levels.

**C. Frozen adaptation policy**

Specify whether models are separately calibrated at each penetration level or whether the 10% model is directly evaluated at other penetration levels.

These answer different scientific questions. Do not mix them.

**D. Interpret 100% correctly**

At 100% CV penetration, the system has complete vehicle observability, but this does not automatically make every predicted latent state equivalent to the simulator's full-state oracle.

Keep the Oracle controller as a distinct reference.

### **4.5 An additional issue: Stage-0 M2 evidence**

The Stage-0 report records:

$$
N(\text{true downstream occupancy}\geq40\%)=0.
$$

This is an important limitation.

It means that the Stage-0 pooled diagnostic does not provide direct evidence about estimator behavior in the high-occupancy regime, despite the importance of M2 and downstream spillback to the proposed mechanism.
v3_stage0_dev_report.md

I would not reject M2 because of this.

But before confirmation, add a DEV-only diagnostic that reports:

- Occupancy distribution by city and scenario.
- M2 error across occupancy quantiles.
- Error specifically during downstream queue formation.
- Whether the estimator systematically underestimates or overestimates near saturation.
- The frequency of downstream blocking events.

The 400S Salt Lake results are especially relevant because the Stage-0 controller analysis identifies a substantial advantage from the spillback-aware control law.

The paper must distinguish between evidence of improved average occupancy prediction and evidence of correct behavior under actual spillback.

## **5. Additional theoretical kill-arguments to anticipate**

There are five questions I expect a strong reviewer to ask.

### **5.1 Is the causal terminology justified?**

Your architecture has mechanism-specific parent sets and physically motivated residuals.

But parent-set separation alone does not establish causal identification.

You should distinguish:

- Mechanistic structure: physically motivated decomposition.
- Causal assumptions: structural relationships and admissible information.
- Statistical identification: what can be inferred from the available observations.
- Interventional validity: whether the learned mechanisms remain valid under domain changes.

I would describe the method as *causal-factored, physics-anchored transfer* rather than claiming that every residual head is causally identified.

### **5.2 Is the physical sandwich projection mathematically feasible?**

The halted and moving constraints are jointly coupled:

$$
\hat N_{\mathrm{halted}}
+
\hat N_{\mathrm{moving}}
\leq
\frac{L_\ell}{L_{\mathrm{jam}}}.
$$

This is sensible, but the proof needs to address the observed lower bounds.

You need to establish that:

1. The feasible set is nonempty whenever the observed counts are feasible.
2. The sequential projection cannot violate the previously imposed lower bound.
3. The resulting effective queue is physically interpretable.
4. The downstream occupancy projection is consistent with the units used by SAGP.

The reported sandwich formulation is a promising foundation, but the theorem should explicitly state its feasibility assumptions.

### **5.3 Does Red-Gated adaptation introduce selection bias?**

The red-gated rule is intuitively reasonable.

However, observations are not randomly sampled with respect to traffic state.

Red/green status is influenced by the controller, which itself responds to queue conditions.

Therefore, the adapted residual relationship can be affected by policy-dependent observation distributions.

You need to explain why restricting halted adaptation to red/CV-halted observations is physically appropriate, and why the resulting fitted parameters are not interpreted as an unbiased population regression.

I would explicitly compare:

- Unrestricted adaptation.
- Red-gated adaptation.
- Red-gated adaptation plus positive-bias suppression on drained green lanes.

That makes the contribution experimentally identifiable.

### **5.4 Is the 5% OOF gate really a safety guarantee?**

No, not in the general statistical sense.

It is a deployment safeguard.

The distinction is important:

- If OOF improvement is below 5%, the model falls back to the prior.
- If OOF improvement exceeds 5%, the model is admitted.
- Admission does not guarantee that future target performance improves.

The last statement is the one you must not overclaim.

Also specify whether the two OOF folds are grouped by independent adaptation seed, temporal blocks, or individual lane-epoch observations. Randomly splitting correlated observations can produce optimistic OOF results.

### **5.5 Does Max-Pressure stability survive the estimator substitution?**

This is probably the most important theoretical question.

You are using an analytical controller with an estimated state, rather than the true queue state.

The original stability result cannot simply be inherited.

The paper should establish a bound on the effect of estimation error on the controller's Lyapunov drift.

If you cannot establish the necessary bound, state that the controller preserves its analytical decision structure and physical safety constraints, while the closed-loop stability guarantee is conditional on estimation accuracy.

Do not claim unconditional Lyapunov stability for the learned-state implementation.

## **6. Final severity classification**

Here is my recommended closure list.

### **P0 — Must fix before virgin confirmation**

1 blocking item

| ID | Finding | Required action |
| --- | --- | --- |
| P0-1 | Confirmatory statistical inference is not sufficiently specified. DEV results have only two independent seeds, and scenario-level observations must not be mistaken for independent replications. | Freeze the seed-level estimand, scenario aggregation, paired inference, bootstrap/permutation procedure and multiplicity family before opening virgin results. |

### **P1 — Strongly recommended before virgin confirmation**

4 items

| ID | Finding | Required action |
| --- | --- | --- |
| P1-1 | Geometry removal and causal factoring are confounded in the Dense-H2O comparison. | Implement and DEV-test Deconfounded Dense-H2O-LQ. Add it to virgin confirmation. |
| P1-2 | LA has insufficient evidence for a reliable city-specific conclusion. Source-Placebo is unexpectedly competitive. | Pre-register 20 LA seeds and test non-inferiority against analytical controls. |
| P1-3 | M2 lacks direct high-occupancy evidence in Stage-0. | Add occupancy-quantile and near-saturation DEV diagnostics before confirmation. |
| P1-4 | Adaptation and OOF safeguards need stronger methodological documentation. | Freeze independent adaptation-draw handling, grouped OOF construction, red-gating diagnostics and nested penetration sampling. |

### **P2 — Paper-stage polish**

| ID | Recommendation |
| --- | --- |
| P2-1 | Formalize the bounded estimation-error / Lyapunov drift proposition. |
| P2-2 | Establish the physical sandwich projection's feasibility and consistency conditions. |
| P2-3 | Distinguish mechanism factoring from formal causal identification. |
| P2-4 | Describe the 5% OOF rule as an admission safeguard, not a statistical guarantee. |
| P2-5 | Add pressure-ranking agreement and green-phase lock-in diagnostics to explain why offline RMSE does not always predict closed-loop performance. |
| P2-6 | Explain why target-only learning collapses under short-window adaptation and distinguish this from geometry shortcut learning. |

## **7. Recommended final confirmation design**

This is the configuration I would freeze.

**Experiment A — Main zero-shot confirmation**

Primary headline

`cfcmt_lq_b0_mp`

- 20 LA seeds.
- 10 Jinan seeds.
- 10 Salt Lake seeds.
- Matched analytical MP, Cons-GP and frozen MPLight-CV comparisons.
- Matched Source-Placebo and Dense ablations.
- Add Deconfounded Dense-H2O-LQ.

**Experiment B — Alternative analytical law**

`cfcmt_lq_b0_sagp`

- Same virgin seeds.
- Same estimator.
- Only the control law changes.

**Experiment C — Few-shot transfer**

`cfcmt_lq_fs30m_mp`

`cfcmt_lq_fs60m_sagp`

- Three independent adaptation draws.
- Nested analysis of test seed and adaptation draw.
- Zero-collapse reporting.

**Experiment D — Penetration sensitivity**

$p_{\mathrm{CV}}=5,10,20,50,100\%$

- Common underlying traffic seeds.
- Nested CV sampling.
- Frozen calibration policy.
- Separate Oracle reference.

One further recommendation: make the main scientific comparison a sequence of nested questions rather than a single leaderboard.

1. Does deconfounding improve cross-city transfer?
2. Does mechanism factoring improve upon deconfounded dense learning?
3. Does source-informed learning outperform target-only learning?
4. Does improved latent-state estimation translate into better analytical control?
5. Does few-shot adaptation improve performance without destabilizing zero-shot behavior?

That sequence will make the paper much harder to attack.

## **8. Final editorial judgment**

My overall assessment is positive, but deliberately conditional.

| Dimension | Assessment |
| --- | --- |
| Scientific motivation | Strong |
| v2 failure diagnosis | Particularly compelling |
| v3 architecture | Well motivated |
| Static-geometry intervention | Strong empirical hypothesis |
| Mechanism-factoring identification | Incomplete |
| Few-shot adaptation design | Promising |
| Analytical control integration | Strong |
| Mathematical guarantees | Require formalization |
| DEV closed-loop results | Encouraging |
| Confirmatory statistical design | Requires correction |

**The most important strategic point:**

Do not let the paper become a claim that a particular combination of HGB, empirical Bayes and SAGP happens to achieve 133.75 seconds.

Your strongest contribution is a more general principle:

> Cross-city traffic-state transfer should separate domain-identifying geometric information from physically meaningful state mechanisms, learn residual corrections around analytical physical anchors, and preserve the structure of an analytical controller when transferring estimated states into closed-loop decisions.

That is a defensible research direction for T-ITS/TR-C.

But the deconfounded dense ablation is essential if you want to establish that the mechanism decomposition contributes beyond simply removing harmful geometry features.

And the stability theorem must be honest about the distinction between physical safety, analytical controller structure and actual closed-loop stability under estimation error.

## **Final gate verdict**

# **VERDICT: revise_before_confirmation**

# **1**

**P0****_****COUNT**

# **4**

**P1****_****COUNT**

**Decision:** Preserve `bd59833e`. Do not touch virgin seeds yet.

Complete P0-1, then implement the P1-1 ablation and freeze the revised confirmation protocol. No architectural rewrite is warranted.

**My final advice:** You are much closer to a credible T-ITS/TR-C contribution than the raw two-seed results alone suggest. The next step is not to optimize the headline number further. It is to make the experiment capable of distinguishing whether the scientific mechanism you discovered is actually responsible for the improvement.

That is what will determine whether this becomes a strong paper rather than simply a successful simulation project.

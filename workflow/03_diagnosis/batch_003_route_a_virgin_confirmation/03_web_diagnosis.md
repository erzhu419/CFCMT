# **Round 3 Final Code-Hub Convergence Review — CFCMT-LQ Route-A**

**VERDICT: CODE_STAGE_COMPLETE**

**My decision is to close the Code Hub and proceed to**`paper-writing-relay`**. No further virgin-seed experiments, hyperparameter tuning, or code modifications are justified by the current evidence.**

However, there is an important distinction: the experimental program is complete, but not every original scientific success gate was achieved. The paper must report the calibrated findings rather than retroactively redefine the original gates as successes.

I reviewed the four documents against one another, particularly the frozen protocol, the row-reconciled handoff, the independent Codex findings, and the updated roadmap.

## **1. Code-stage convergence verdict**

### **1.1 Why I approve closure**

The most important achievement is not simply the final 159.48-second result. It is that the experimental design now provides a reasonably well-separated examination of the three central architectural decisions.

| Architecture | 3-city wait | LA collapses | Interpretation |
| --- | --- | --- | --- |
| Dense-H2O-LQ | 260.76 s | 19/20 | Unfactored, static geometry included |
| Deconfounded-Dense | 197.91 s | 4/20 | Static geometry removed |
| CFCMT-LQ B=0 MP | **159.48 s** | **1/20** | Additional causal parent factoring |

Strongest mechanistic evidence

The successive improvements are:

- Geometry deconfounding: −62.85 seconds.
- Additional causal parent factoring: −38.44 seconds.
- Overall improvement: −101.28 seconds relative to Dense-H2O-LQ (approximately 38.8%).

There is also a meaningful reduction in LA collapse frequency.

But there is an important statistical qualification: the second transition is not independently established by the pre-registered arithmetic-mean test. Its Family-1 comparison has Holm-p = 1.0, while the exploratory paired-index Wilcoxon comparison has Holm-p = 0.03774.

Therefore, this is strong mechanistic and empirical evidence, not conclusive confirmatory proof of the isolated causal contribution.

### **1.2 Confirmation evidence**

| Evidence | Result | Assessment |
| --- | --- | --- |
| Main matrix | 2,880/2,880 | Complete |
| Experiment C | 720/720 | Complete |
| Experiment D | 2,400/2,400 | Complete |
| SUMO parity | 1.22.0 | Verified |
| Frozen code | `45d02f64` | No Python/shell code changes |
| Automated tests | 25/25 | Pass |
| Globally untouched replication | 10 seeds per panel | Complete |
| Source simulation budget | 16 hours | Gate met |
| Nested penetration curve | 5 levels | Gate met |

One accounting distinction deserves preservation:

- 6,000 committed receipt rows.
- 5,520 distinct evaluated cells after removing duplicated Experiment D 10% cells.
- 5,400 newly evaluated non-frozen cells.
- 120 frozen RL benchmark cells.

These are different quantities and must not be used interchangeably.

### **1.3 What remains scientifically unresolved**

The original roadmap has six gates.

| Gate | Final status |
| --- | --- |
| G1: Offline estimation and factoring isolation | MET |
| G2: Confirmatory closed-loop dominance and LA NI | PARTIALLY MET |
| G3: Zero-collapse adaptation robustness | NOT MET |
| G4: Penetration curve | MET |
| G5: Compute efficiency | MET |
| G6: Dual-model convergence | Requires updated Codex closure acknowledgement |

The important point is that G2 and G3 were not fully achieved.

This does not prevent code-stage closure. It determines the boundaries of the scientific contribution.

I would not spend another round attempting to force G2 or G3 to pass. The original virgin-seed evidence has already been observed. Any subsequent adjustment would create a new experimental generation requiring new untouched confirmation seeds.

**Recommendation: Freeze Route-A. Do not reopen the confirmation experiment.**

## **2. Referee-proof statistical framing: LA heavy-tailed bistability**

This is the most important part of the eventual manuscript.

The central statistical mistake to avoid is presenting the collapse-rate improvement as though it establishes statistically significant superiority in mean waiting time.

Those are different estimands.

### **2.1 What the confirmatory tests actually establish**

The complete results should be presented as follows.

| Confirmatory family | Significant results | Actual conclusion |
| --- | --- | --- |
| Family 1: 3-city mean waiting time | 2/8 | Significant against Dense-MP and Target-Only-MP |
| Family 1: vehicle-hours | 2/8 | Same two comparisons |
| Family 2: frozen MPLight-CV | 0/2 | No significant waiting-time superiority |
| Family 3: LA superiority | 0/6 | No significant superiority |
| Family 3: LA non-inferiority | 0/4 | No NI criterion established |

The failed LA non-inferiority results are particularly important.

The upper 95% confidence limits are +63.12 to +120.26 seconds against the pre-registered +5-second margin.

You cannot claim LA non-inferiority.

You cannot claim statistically established LA superiority.

And you cannot reinterpret failure to reject the superiority null as evidence of equivalence.

### **2.2 The correct interpretation of LA**

The observations support a heavy-tailed, operationally discontinuous performance regime.

The primary arm has:

- 1/20 LA collapses.
- 19/20 non-collapsing seeds.
- A collapse on seed `920101`, with 1,217.2 seconds waiting.
- A 5% observed collapse frequency.

The collapse observations across non-Oracle policies span approximately 486.59–2,219.07 seconds.

This creates a fundamental distinction between:

1. Typical performance under non-collapsing conditions.
2. Arithmetic-mean performance including catastrophic gridlock events.
3. Operational probability of entering the collapse regime.

The mean sign-flip test evaluates the first two together through the arithmetic-mean estimand. It does not independently establish the third.

**Recommended manuscript wording:**

> Los Angeles exhibits a heavy-tailed, operationally discontinuous performance regime in which a small number of gridlock episodes exert substantial influence on arithmetic-mean waiting-time comparisons. Under the pre-registered 20-seed analysis, CFCMT-LQ achieved a 5% observed collapse frequency (1/20), substantially lower than the 10%–100% frequencies observed among the other non-Oracle comparator policies. Nevertheless, the pre-registered mean-based superiority and non-inferiority criteria for Los Angeles were not satisfied. We therefore interpret the collapse-frequency reduction as an operational robustness finding rather than evidence of statistically established mean-performance superiority or non-inferiority.

This is defensible and does not conceal the failed tests.

### **2.3 How to present the supporting evidence**

The supporting evidence should be arranged in a strict hierarchy.

**First: Primary confirmatory evidence**

Family 1, Family 2 and Family 3, including every nonsignificant comparison and failed NI check.

**Second: Globally untouched replication**

Sub-Cohort B:

- 6/8 waiting-time comparisons significant after Holm correction.
- 0/10 LA collapses for the primary arm.
- Cons-SAGP: Holm-p = 0.05196.
- Source-Placebo: Holm-p = 0.1171.

This is particularly valuable because these seeds were not previously used in Route-A or legacy development.

However, do not call this a second independent 20-seed confirmation. It is a separately reported 10-seed replication cohort within the registered design.

**Third: City-specific exploratory analyses**

| City | Significant comparisons |
| --- | --- |
| Jinan | 8/8 |
| Salt Lake City | 6/8 |
| Los Angeles | 2/8 |

These results suggest geographical heterogeneity in performance.

**Fourth: Exploratory Wilcoxon analysis**

The eight-pair Holm-adjusted results are:

| Comparator | Holm-adjusted p |
| --- | --- |
| Cons-GP | 0.02193 |
| MaxRed-Cons-GP | 0.02193 |
| Cons-MP | 0.1087 |
| Cons-SAGP | 0.1517 |
| Dense-MP | 0.004099 |
| Deconfounded-Dense-MP | 0.03774 |
| Target-Only-MP | 0.0008392 |
| Source-Placebo-MP | 0.1517 |

Five of eight comparisons are significant.

These must remain explicitly exploratory. They cannot replace the pre-registered arithmetic-mean sign-flip results.

### **2.4 An important statistical safeguard**

Do not write:

> The arithmetic-mean test is underpowered because LA is heavy-tailed, and the Wilcoxon test demonstrates that the method is superior.

That would invite a strong reviewer objection.

Instead, distinguish the estimands:

- Mean sign-flip: evidence about arithmetic-mean performance.
- Wilcoxon: evidence about paired rank/distributional differences.
- Collapse frequency: evidence about observed operational failure incidence.
- Completion ratio: evidence about system completion performance.

The results are complementary, not interchangeable.

Also, 1/20 versus 10%–100% is a descriptive observed-frequency comparison. Unless an appropriate pre-specified inferential analysis is supplied, do not describe the reduction as statistically significant.

## **3. Zero-shot versus few-shot: final positioning**

Primary contribution: B=0

I strongly agree with the frozen protocol's decision to designate `cfcmt_lq_b0_mp` as the primary theoretical and operational configuration.

The experiment provides a particularly useful result:

**The zero-shot configuration outperformed its few-shot alternatives on the three-city average.**

### **3.1 Experiment C**

| Configuration | Mean waiting time | Between-draw SD |
| --- | --- | --- |
| B=0 MP | 179.26 s | Not estimated as a three-draw adaptation dispersion |
| FS30m MP | 190.99 s | 18.86 s |
| Target-Only FS30m MP | 249.40 s | 60.29 s |

The few-shot EB method:

- Did not beat zero-shot B=0 on mean waiting time.
- Reduced between-draw SD by 3.20× relative to matched-budget Target-Only.
- Reduced the LA collapse count from 16/30 to 4/30.
- Still failed the strict zero-collapse criterion.

One critical qualification: the 3.20× result compares EB against Target-Only, not EB against B=0.

Do not imply that EB has demonstrated greater stability than the zero-shot model itself.

### **3.2 Recommended scientific hierarchy**

I recommend this structure:

**Primary contribution: Zero-shot causal-factored latent queue transfer**

`cfcmt_lq_b0_mp`

- No target ground-truth labels.
- No target-specific supervised calibration.
- Physical anchors.
- Three head-specific causal parent sets.
- Joint physical projection.
- Analytical Max-Pressure control.

**Secondary contribution: Red-Gated Empirical-Bayes adaptation**

The few-shot mechanism should be presented as an optional calibration layer.

Its contribution is not improved mean performance over B=0.

Its contribution is more bounded adaptation variability relative to Target-Only learning, with substantially fewer observed LA collapses.

### **3.3 Suggested manuscript positioning**

> CFCMT-LQ is primarily a zero-shot cross-city latent-state transfer framework. Its principal operational configuration requires no target-domain ground-truth labels and directly couples transferred physical-state estimates with an analytical Max-Pressure controller. Red-Gated Empirical-Bayes adaptation is retained as an optional calibration mechanism. Although it did not improve average waiting time over the zero-shot configuration in the three independent adaptation draws, it exhibited substantially lower between-draw variability than matched-budget Target-Only adaptation.

This is stronger scientifically than claiming that the few-shot system improves everything.

## **4. Experiment D: an important contribution that deserves prominence**

I would give Experiment D more prominence than a conventional supplementary experiment.

The nested penetration curve provides evidence that the proposed estimator responds consistently to increasing CV availability.

CFCMT-LQ B=0 MP: CV penetration response

Three-city mean waiting time across the five nested CV penetration levels; lower is better.

The primary arm improves monotonically:

208.44 → 179.26 → 155.70 → 116.21 → 103.95 seconds.

At 100% penetration, it approaches the Oracle-MP reference of 101.63 seconds.

The final gap is only 2.32 seconds.

There are three claims worth making:

1. Monotonic closed-loop waiting-time improvement across all five evaluated penetration levels.
2. Improvement over Cons-MP at all five levels.
3. Convergence toward the full-state Oracle-MP reference at full penetration.

One limitation must be explicit: the experiment establishes closed-loop outcome convergence, not a separately measured convergence of offline estimation bias or shockwave reconstruction error.

Also, avoid calling this a continuous monotonicity theorem. Five discrete evaluated penetration levels establish an empirical monotonic trend, not a mathematical guarantee for every intermediate penetration.

# **5. Paper-stage blueprint: IEEE T-ITS / TR-C**

I recommend a paper organized around one central proposition:

**Cross-city traffic-state transfer should transfer physically interpretable latent states rather than directly transfer topology-dependent control policies.**

This is the actual conceptual contribution.

The paper should not become a catalogue of experiments.

## **5.1 Proposed title**

**Causal-Factored Latent Queue Transfer for Zero-Shot Cross-City Traffic Signal Control Under Sparse Connected-Vehicle Observations**

This title makes four things explicit:

- Causal-factored architecture.
- Latent queue estimation.
- Zero-shot transfer.
- Sparse CV observation conditions.

It avoids claiming universal traffic-control superiority.

## **5.2 Recommended paper structure**

| Section | Content | Purpose |
| --- | --- | --- |
| 1. Introduction | Cross-city transfer problem, limitations of policy transfer, research gap | Establish motivation |
| 2. Problem Formulation | Partial CV observation, local lane coordinates, transfer objective | Mathematical formulation |
| 3. CFCMT-LQ Architecture | M1a, M1b, M2 and physical anchors | Core methodological contribution |
| 4. Physical Constraints and Control | Sandwich projection, effective demand, Max-Pressure | Mathematical foundation |
| 5. Experimental Design | Cities, seeds, baselines, simulator, frozen protocol | Reproducibility |
| 6. Results | Offline estimation, ablation, main confirmation, robustness, penetration | Empirical evidence |
| 7. Discussion | LA bistability, limitations, adaptation, deployment implications | Scientific interpretation |
| 8. Conclusion | Contributions and boundaries | Final synthesis |

## **5.3 Headline tables**

I recommend six principal tables.

| Table | Contents | Priority |
| --- | --- | --- |
| Table I | Three-city network characteristics and CV observation configurations | Essential |
| Table II | M1a/M1b/M2 physical anchors, parent sets and output states | Essential |
| Table III | Offline q_eff and downstream occupancy estimation errors | Essential |
| Table IV | Main 20-seed comparison: all major policies, three-city mean, city results and collapse rates | Essential |
| Table V | Complete pre-registered Families 1–3 and Sub-Cohort A/B statistical results | Essential |
| Table VI | Experiment C adaptation draws and Experiment D penetration results | Essential |

The full 25-policy matrix can be placed in the Electronic Companion, with a concise headline comparison in the main paper.

Do not omit unsuccessful statistical tests from the companion.

## **5.4 Headline figures**

**Figure 1 — Overall CFCMT-LQ architecture**

Partial CV observations → physical anchors → three latent mechanisms → joint projection → effective lane demand → Max-Pressure controller.

**Figure 2 — Mechanism-specific causal parent structure**

Separate M1a, M1b and M2 parent sets, highlighting shared and distinct physical variables.

**Figure 3 — Near-factorial ablation**

Dense → Deconfounded-Dense → CFCMT-LQ, showing both mean waiting time and LA collapse frequency.

**Figure 4 — LA heavy-tailed operational behaviour**

Seed-level waiting-time distributions, completion ratios and collapse observations. Do not show only aggregate means.

**Figure 5 — CV penetration response**

Five penetration levels, with separate city panels and the Oracle-MP reference.

**Figure 6 — Zero-shot versus few-shot adaptation**

Independent draws, mean performance, between-draw variability and LA collapse counts.

These are figure concepts, not claims that the illustrations are already generated from the experimental data. The actual figures must be produced directly from the audited receipts.

## **5.5 Mathematical propositions and theorem structure**

I recommend three theoretical components.

**Theorem 1 — Physical projection feasibility**

Establish the feasibility of the jointly projected halted and moving queue estimates under the observed-CV lower bounds and lane-storage constraints.

Important distinction: this is a physical-state feasibility result, not a guarantee that the traffic network cannot gridlock.

**Theorem 2 — Analytical action-margin preservation**

Show conditions under which the estimated pressure preserves the analytical controller's selected action when estimation errors are sufficiently small relative to the action margin.

This is potentially an important contribution because it connects estimation quality directly to control decisions.

**Theorem 3 — Practical Lyapunov drift bound**

Establish a practical drift bound that depends on the state-estimation error.

Do not claim unconditional Max-Pressure stability.

The protocol explicitly restricts the stability statement to a bound conditioned on estimation error.

I would also include a short proposition or corollary connecting the physical-state error bounds to the resulting pressure-estimation error.

Only promote these to formal theorems if the complete assumptions and proofs are actually present and verified in the manuscript. The roadmap's descriptions alone do not establish proof validity.

# **6. Mandatory claim boundaries before paper submission**

These are the claims I would specifically defend against a hostile T-ITS/TR-C reviewer.

| Topic | Acceptable claim | Unacceptable claim |
| --- | --- | --- |
| Causal mechanism | Causal-factored physical mechanism architecture | Fully identified causal model |
| Transfer | Zero-target-label cross-city transfer | Universal cross-city generalization |
| LA performance | Lowest observed non-Oracle collapse frequency among the comparator policies | Statistically significant LA superiority |
| LA safety | Lower observed collapse incidence | Guaranteed zero gridlock |
| Statistical inference | Significant against 2/8 Family-1 comparators | Significant against all baselines |
| Few-shot | Lower draw variability than matched Target-Only | Few-shot outperforms zero-shot |
| Penetration | Monotonic improvement at five evaluated levels | Theoretical monotonicity at every penetration |
| Oracle | Approaches full-state Oracle-MP at 100% CV | Matches Oracle in all operating conditions |
| Stability | Practical Lyapunov drift bound under stated estimation-error assumptions | Unconditional stability guarantee |
| Compute | 16 source simulation-hours | 82.6× overall computational speedup |

One additional issue deserves attention: the protocol identifies a two-seed moving OOF projection proxy during few-shot adaptation. This must be transparently described in the methods and limitations, rather than silently presenting it as a fully nested joint-OOF procedure.

The different treatment of non-incoming downstream links must also be documented. The Oracle, Cons and learned estimators do not use identical downstream exit-conversion formulas in that situation.

These are exactly the implementation details that a careful reviewer may investigate when assessing whether the comparison is fair.

# **7. Final convergence decision**

There are three distinct conclusions.

**A. Code integrity: PASS**

Frozen code, simulator parity, complete receipt matrices, no post-freeze code modifications and automated tests all support closure.

**B. Experimental integrity: PASS, with documented limitations**

The original protocol was retained. Failed tests were not replaced with new primary tests. The virgin data were not used for retuning.

The revised handoff corrects the three major ledger issues identified in the Codex audit:

1. Complete reporting of Family 2, Family 3 and failed NI results.
2. Correct LA collapse counts and city-level dominance qualifications.
3. Correct cell-level adaptation-collapse accounting.

The Codex audit itself still records those findings as P1. Consequently, it should be treated as the original findings report, not as an independently refreshed closure certificate. I recommend obtaining a short read-only Codex acknowledgement of the corrected handoff before declaring dual-model convergence fully aligned. This requires no code change or new experiment.

**C. Scientific contribution: GO, with calibrated claims**

The strongest contribution is the combination of:

- Physical-state rather than direct-policy transfer.
- Three head-specific causal-factored latent mechanisms.
- Joint physical feasibility projection.
- Zero-shot deployment under sparse CV observation.
- Analytical control coupling.
- Empirical improvement across the evaluated CV penetration levels.

The LA statistical limitations do not invalidate this contribution. They constrain its generality and the strength of its performance claims.

## **Final action recommendation**

Proceed to `paper-writing-relay` using the following frozen decisions:

1. Keep `cfcmt_lq_b0_mp` as the sole primary configuration.
2. Retain the three-step near-factorial ablation.
3. Report all confirmatory tests, including failures.
4. Present Sub-Cohort B as supporting replication.
5. Present city-specific and Wilcoxon analyses as exploratory.
6. Position EB adaptation as optional, not as the headline improvement.
7. Make the five-level penetration experiment a major result.
8. Preserve the distinction between state-estimation feasibility and traffic-network stability.
9. Never reopen the virgin seeds for tuning.
10. Obtain the updated read-only Codex ledger-closure acknowledgement before final paper-stage convergence.

**Final machine-readable decision:**

纯文本

`VERDICT: code_stage_complete
P0_COUNT: 0
P1_COUNT: 0
GOAL_ACHIEVED: true
DISAGREEMENT: minor`

`GOAL_ACHIEVED: true` refers to the Code Hub's completion and evidence handoff, not achievement of every original scientific success gate. `DISAGREEMENT: minor` reflects the outstanding independent Codex acknowledgement, not a disagreement over the reconciled experimental findings.

**My final recommendation: Freeze**`45d02f64`**. Close Route-A Code Hub. Move to paper writing without another experimental tuning cycle.**

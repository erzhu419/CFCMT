# **Round-2 IEEE TVT Independent Review Report**

Minor revision recommended

**Materials reviewed**

- `main(1).tex`: complete LaTeX manuscript source.
- `main_review_150dpi(1).pdf`: regenerated 15-page compiled manuscript.
- Mathematical derivations, theorem statements, equations, tables, experimental claims, figure captions, bibliography presentation, and rendered page layouts.

## **1. Overall editorial assessment**

Round 2 represents a substantial improvement over the previous submission.

The two principal revisions address the right problems rather than merely changing the presentation:

1. Theoretical guarantees are now connected to the actual deployed Max-Pressure controller, rather than relying on an insufficiently specified generic pressure formulation.
2. The feature-set accounting now has complete inclusion–exclusion arithmetic, making the 48-feature deconfounded representation auditable.
3. The manuscript is considerably more honest about the limitations of its theoretical guarantees and experimental evidence.
4. The empirical narrative is appropriately restrained, particularly regarding Los Angeles, where the confirmatory superiority and non-inferiority tests remain unsuccessful.

My assessment is that the manuscript is now close to publication quality.

However, I found one remaining theoretical clarification that should be resolved before submission, together with a minor production inconsistency.

Importantly, I distinguish between defects in the mathematical validity of the main result and qualifications needed to make its claimed special case completely rigorous.

## **2. P1 verification: Theorem 3 and deployed Max-Pressure**

**Location:** Section IV-E, pages 6–7; Appendix A, pages 13–14.

Core derivation verified

### **2.1 Generalized finite-action score theorem**

The revised Theorem 2 correctly generalizes the result to arbitrary finite-action score functions:

$$
S_i,\widehat S_i:\mathcal A_i\rightarrow\mathbb R.
$$

The two conclusions are mathematically correct:

Action preservation:

$$
\varepsilon_S<\frac{\gamma_S}{2}
\implies
\hat a_i=a_i^\star.
$$

Score regret:

$$
0\leq S_i(a_i^\star)-S_i(\hat a_i)
\leq 2\varepsilon_S.
$$

The proof in Appendix A uses the standard add-and-subtract argument and correctly handles arbitrary finite action sets.

This is a genuine improvement: the theorem is no longer artificially tied to one particular pressure formulation.

### **2.2 Exact connection to deployed MP**

The revised Equation (15) explicitly defines the deployed controller:

$$
P_i(a;\hat q)=
\sum_{\ell\in G_i(a)}
\left(
\hat q_{\mathrm{eff},\ell}
-
\hat q_{\mathrm{down}}(\ell,a)
\right).
$$

The manuscript now distinguishes three quantities:

- Estimated pressure based on reconstructed latent states.
- Ground-truth effective-demand pressure.
- True routing- and service-weighted network pressure.

This distinction is essential.

The new discrepancy decomposition is:

$$
\max_{a_i}
|W_i(a_i;x)-\kappa P_i(a_i;\hat q)|
\leq
\kappa\varepsilon_i+\delta_i^{\mathrm{law}}.
$$

The triangle inequality establishes this decomposition correctly.

In particular, the deterministic surrogate-law discrepancy is not incorrectly attributed to the learned estimator.

This is an important conceptual improvement.

### **2.3 Theorem 3: Lyapunov derivation**

I independently checked the principal steps.

The queue dynamics are:

$$
x_\ell(t+1)
=
x_\ell(t)-d_\ell(t)+A_\ell(t)
+\sum_k r_{k\ell}d_k(t).
$$

The proof correctly:

1. Expands the quadratic Lyapunov function.
2. Bounds the second-moment contribution.
3. Accounts for incomplete discharge when the queue is smaller than its saturation service.
4. Establishes the true-pressure regret bound.
5. Compares the resulting decentralized action profile with the stabilizing stationary policy.
6. Obtains the time-averaged queue bound.

One particularly important detail is correct.

The manuscript uses:

$$
W_i(\hat a_i;x)
\geq
W_i(a_i^\star;x)
-
2(\kappa\varepsilon_i+\delta_i^{\mathrm{law}}).
$$

The factor of two applies to both estimation discrepancy and surrogate-law discrepancy.

The subsequent definition

$$
\Xi(t)=
\sum_i
(\kappa\varepsilon_i(t)+\delta_i^{\mathrm{law}}(t))
$$

is therefore consistent with the final drift inequality:

$$
\mathbb E[\Delta V\mid x]
\leq
B-\eta\|x\|_1+2\mathbb E[\Xi\mid x].
$$

I found no missing factor of two in this derivation.

The finite second-moment constant and the additional incomplete-discharge correction are also consistent with the proof.

### **2.4 Remaining P1: The homogeneous-rate special case needs one precise qualification**

**Location:** Section IV-E, Equation (21), immediately following the definition of $\delta_i^{\mathrm{law}}$.

The manuscript claims that:

$$
\delta_i^{\mathrm{law}}\equiv0
$$

in the homogeneous-rate, uniform-exit special case, with:

$$
r_{\ell k}
=
|\mathcal O_i(\ell,a_i)|^{-1}.
$$

There is a subtle modeling inconsistency here.

In Equation (20), $r_{k\ell}$ is introduced as a fixed routing fraction in the queue dynamics.

However, the special-case expression above makes the routing fraction dependent on the intersection phase $a_i$, if the phase changes the applicable outgoing-lane set.

These are not automatically the same mathematical model.

The zero-mismatch result is valid if the following conditions are made explicit:

- The outgoing-lane set used by the routing model is consistent with the outgoing-lane set used by the deployed pressure law.
- The routing fractions are uniform over that common set.
- The service-rate and effective-demand scaling conventions agree.

Alternatively, introduce explicitly phase-dependent routing fractions and adjust the queue dynamics and stability-region formulation accordingly.

**Recommended repair:** Retain the existing fixed-routing model and state the zero-mismatch result only for the special case in which the routing matrix and deployed exit aggregation coincide.

This is a localized theoretical clarification. It does not invalidate the general discrepancy decomposition or the drift bound, which already accommodates nonzero $\delta_i^{\mathrm{law}}$.

My classification is P1 because the manuscript specifically advertises an exact theoretical connection in this special case.

## **3. P1 verification: Inclusion–exclusion accounting**

**Location:** Section IV-A, Table I, Figure 2(a), page 4–5.

PASS

The revised accounting is correct.

| Intersection | Cardinality |
| --- | --- |
| $M_{1a}\cap M_{1b}$ | 9 |
| $M_{1a}\cap M_2$ | 2 |
| $M_{1b}\cap M_2$ | 1 |
| Triple intersection | 1 |

The inclusion–exclusion calculation is:

$$
28+16+15-9-2-1+1=48.
$$

The manuscript also explains the shared dynamic core and the specific overlap categories.

Figure 2(a) visually communicates the distinction between:

- Five excluded static-geometry variables.
- Nine shared dynamic variables.
- Three mechanism-specific parent sets.
- Three reconstructed latent states.

The important distinction between excluding raw geometry and retaining physical geometry inside deterministic anchors and storage constraints is maintained.

I found no remaining arithmetic or conceptual defect in this revision.

**P1-1: Closed.**

## **4. P2 verification: Experimental rigor and claim boundaries**

### **4.1 Main experimental results**

**Location:** Section V, pages 8–12; Tables III–VI.

PASS

The main results are internally consistent.

| Result | Reported value |
| --- | --- |
| Total distinct evaluation cells | 5,520 |
| Zero-shot composite waiting time | 159.48 s |
| Zero-shot system vehicle-hours | 490.62 veh-h |
| Completion rate | 86.79% |
| Los Angeles collapse frequency | 1/20 |
| Disjoint Cohort B significant comparisons | 6/8 |
| Penetration levels | 5 |

The most important editorial decision is that the authors do not claim universal statistical superiority.

In particular, the manuscript explicitly acknowledges:

- Family 1 does not establish superiority against most analytical baselines.
- Family 2 does not establish statistically significant waiting-time superiority over MPLight-CV.
- Family 3 fails its prescribed Los Angeles non-inferiority tests.
- The Los Angeles result is interpreted as an operational robustness observation, not proven mean superiority.

This is appropriate for an IEEE TVT submission.

### **4.2 Sequential ablation**

**Location:** Section V-D, pages 10–11; Figure 4.

The sequential ablation is presented with appropriate restraint.

Sequential ablation: three-city mean waiting time

Reported mean waiting time in seconds; lower is better.

The two improvements are distinguishable:

- Geometry deconfounding: 260.76 → 197.91 s.
- Causal factoring: 197.91 → 159.48 s.

The manuscript correctly identifies this as a sequential ablation rather than claiming that it establishes fully independent factorial effects.

**PASS.**

### **4.3 Multi-draw adaptation**

**Location:** Section V-E, Figure 5, Table VI(a).

The revised description appropriately separates:

- Zero-shot performance.
- Few-shot performance.
- Between-draw variability.
- Los Angeles collapse frequency.

The reported 3.20× variability reduction is correctly framed as a comparison with matched-budget Target-Only learning.

The authors also acknowledge that few-shot adaptation does not consistently outperform zero-shot transfer.

This is scientifically preferable to portraying calibration as universally beneficial.

**PASS.**

### **4.4 Penetration study**

**Location:** Section V-F, Figure 6, Table VI(b).

The manuscript correctly limits its monotonicity claim to the primary zero-shot MP configuration and the five experimentally evaluated penetration levels.

The wording does not establish continuous monotonicity over all possible penetration rates.

The convergence toward Oracle-MP at 100% CV is also reported with the appropriate qualification.

**PASS.**

### **4.5 Implementation-parity disclosures**

**Location:** Section IV-C, IV-D, and Section VI.

The revised disclosures are particularly valuable.

They distinguish:

- Inlet-pooled downstream estimates versus phase-active Oracle exits.
- Percentage versus fractional occupancy conventions.
- Optional EB active-row fitting and deployment gating.
- The two-seed moving-head OOF capacity proxy.
- The exact scope of the 1/20 Los Angeles collapse comparison.

These details make it much harder for reviewers to mistake implementation-specific differences for methodological advantages.

**PASS, subject to final source-code verification.**

I cannot independently certify the actual SUMO execution or controller implementation from the manuscript and PDF alone.

## **5. P2 verification: Presentation and production quality**

I inspected the compiled PDF rather than relying exclusively on LaTeX source.

| Item | Assessment |
| --- | --- |
| Submission metadata placeholders | PASS |
| Orphaned Appendix A heading | PASS |
| Abstract length | PASS, 189 words |
| Reference formatting | Minor discrepancy |
| Table-column readability | PASS |
| Figure 1 readability | PASS |
| Figure 2 feature-set presentation | PASS |
| Figure 5 curve clearance | PASS |
| Terminology consistency | PASS |
| Overall page layout | PASS |

### **One remaining production discrepancy**

**Location:** End of `main.tex`.

The user-provided revision summary specifies:

LaTeX

`\IEEEtriggeratref{29}`

However, the actual uploaded source contains:

LaTeX

`\IEEEtriggeratref{36}`

This is a source-summary mismatch.

It is not automatically a publication blocker: the rendered references are present, and the PDF does not exhibit an obvious catastrophic layout defect.

Nevertheless, verify whether 36 is intentional. Do not change it mechanically to 29 without checking the resulting two-column reference layout.

I found no `XX` or `DOI` placeholders in the source.

The compiled manuscript is 15 pages, and the rendered figures and tables are generally readable at the supplied review resolution.

## **6. Final reviewer assessment**

### **Referee 1 — Methodology and Theory**

**Assessment: Minor revision**

The physical anchors, deconfounded mechanism heads, joint sandwich projection, effective-demand sensitivity result, and generic finite-action score theorem are now coherently connected.

The new Lyapunov analysis is substantially more meaningful because it explicitly separates:

$$
\underbrace{\kappa\varepsilon_i}_{\text{estimation error}}
+
\underbrace{\delta_i^{\mathrm{law}}}_{\text{surrogate-law mismatch}}.
$$

The remaining concern is the exact zero-mismatch special case's fixed-versus-phase-dependent routing convention.

### **Referee 2 — Empirical Rigor and Statistics**

**Assessment: Strong**

The experimental reporting is unusually transparent.

The manuscript does not conceal failed confirmatory tests or turn exploratory results into confirmatory evidence.

The disjoint replication cohort is especially valuable.

I would not request additional large-scale experiments based on the material reviewed.

### **Referee 3 — Narrative and Presentation**

**Assessment: Strong**

The narrative now has a recognizable scientific progression:

1. Sparse CV observability creates latent-state estimation difficulties.
2. Static geometry creates cross-city confounding.
3. Causal factoring separates distinct physical mechanisms.
4. Joint projection enforces conditional physical consistency.
5. Analytical MP uses the reconstructed states without requiring target-city policy training.
6. Experiments establish both advantages and operational limitations.

The distinction between knowledge-guided causal factoring and statistically identified causal discovery is also important and appropriately acknowledged.

### **Senior Associate Editor**

The manuscript has moved beyond the situation in which its principal theoretical contribution is insufficiently connected to the actual deployed controller.

The revised Theorem 3 is a meaningful contribution, although its stability result remains conditional on the stated point-queue abstraction and bounded discrepancy assumptions. The manuscript appropriately acknowledges the finite-storage limitation.

I would not require another major experimental campaign.

The remaining work is localized.

## **7. Required closure checklist**

| ID | Finding | Status |
| --- | --- | --- |
| R1-P1-1 | Feature-set inclusion–exclusion | Closed |
| R1-P1-2 | Deployed MP and Theorem 3 connection | One qualification remains |
| R1-P2-1 | Metadata placeholders | Closed |
| R1-P2-2 | Appendix heading | Closed |
| R1-P2-3 | Reference layout | Verify trigger value |
| R1-P2-4 | Table readability | Closed |
| R1-P2-5 | Figure corrections | Closed |
| R1-P2-6 | Terminology and prose | Closed |
| R1-P2-7 | Implementation-parity disclosure | Manuscript disclosure closed |

### **My recommended final two actions**

1. Clarify the fixed-routing versus phase-dependent uniform-exit condition in the zero-mismatch special case.
2. Verify the intentional use of `\IEEEtriggeratref{36}` against the actual reference layout.

Neither requires redesigning the method.

**I would not recommend changing the main experimental claims, adding new ablations, or weakening the primary contribution.**

## **8. Convergence summary**

纯文本

`P0_COUNT: 0
P1_COUNT: 1
P2_COUNT: 1
NEW_DIRECTION: false
DISAGREEMENT: minor
GOAL_ACHIEVED: false
VERDICT: minor_revision`

**Final decision:** The Round-2 manuscript is close to ready for submission to IEEE Transactions on Vehicular Technology. The remaining theoretical issue is narrowly scoped to the exact special-case equivalence, not the general Lyapunov discrepancy-bound construction. I recommend one targeted correction and a final production check, rather than another full revision cycle.

*Scope note: This is an independent manuscript/source review. I have not independently rerun SUMO, reproduced the statistical tests from raw seed-level data, or audited the underlying implementation repository and external bibliographic records.*

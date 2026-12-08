已分析

已分析

# **IEEE Transactions on Vehicular Technology — Independent Editorial Review**

**Manuscript:** *Causal-Factored Latent Queue Transfer for Zero-Shot Cross-City Traffic Signal Control Under Sparse Connected-Vehicle Observation*

**Review standard:** IEEE TVT Tier-A, with emphasis on theoretical validity, experimental credibility, reproducibility, and production readiness.

**Materials examined:**

- `main.tex` — complete manuscript source.
- `main_review_150dpi.pdf` — all 15 rendered pages, including Figures 1–6 and Tables I–VI.

## **Executive editorial assessment**

Major revision recommended

This is a substantially more mature manuscript than a conventional simulation-driven traffic-control paper. Its strongest contribution is not simply another learned traffic signal controller. It is the separation of cross-city state estimation from city-specific policy transfer, with three complementary mechanisms:

1. Physical anchors derived from sparse CV observations.
2. Geometry-deconfounded, mechanism-specific residual estimation.
3. Joint physical projection followed by analytical Max-Pressure control.

The experimental narrative is also unusually candid. In particular, the manuscript does not conceal the failed Los Angeles non-inferiority tests, distinguishes the confirmatory arithmetic-mean results from exploratory Wilcoxon results, and acknowledges that zero-shot performance is not uniformly superior under every statistical estimand.

However, I identify a substantive theoretical issue that prevents unconditional acceptance, alongside several important reproducibility and presentation issues.

The most important distinction is between:

- **The validity of the individual mathematical results**, and
- **Whether those results actually establish the closed-loop guarantee claimed for the implemented controller.**

These are not equivalent. The manuscript is much closer to establishing the former than the latter.

I would not recommend additional simulations at this stage. The 5,520-run experimental program should remain frozen. The principal work should be mathematical clarification, consistency verification, and manuscript refinement.

# **Part I. Three-Referee Panel**

## **Referee 1 — Methodology and Theory**

**Overall assessment: Strong methodological architecture; one important theorem-to-controller connection requires correction.**

### **1.1 Conceptual positioning: latent-state transfer versus policy transfer**

**Assessment: Strong. Minor revision.**

The central positioning in Section I is appropriate:

> "cross-city traffic-control transfer under sparse V2I sensing should transfer physically interpretable, lane-level latent states rather than topology-dependent control policies."

This is the manuscript's strongest conceptual proposition.

The distinction is meaningful because the physical quantities being transferred—halted queue count, moving demand, and downstream occupancy—have a more consistent interpretation across cities than phase-specific action representations.

The argument is particularly convincing given the different phase cardinalities:

$$
K_i\in\{2,4,8\}.
$$

It also gives the architecture a clear division of responsibilities:

- Learning estimates latent physical states.
- Physical constraints regulate those estimates.
- Analytical control converts them into phase decisions.

This is preferable to presenting CFCMT-LQ as another general cross-city RL architecture.

**One important qualification:** Avoid implying that the estimator is universally topology-invariant. It is designed to exclude explicit topology fingerprints from its residual inputs, but its physical anchors, neighbor features, and storage constraints still depend on local network structure.

Recommended wording:

"topology-independent state representation under locally parameterized traffic-flow constraints."

This is more defensible than an unrestricted claim of topology invariance.

### **1.2 Static-geometry deconfounding**

**Assessment: Strong idea; moderate reproducibility concern.**

Section III-B, particularly equations (8)–(10), provides a coherent explanation of how static geometry enters the physical anchors without being supplied directly to the residual learners.

This is an important distinction. The paper does not simply remove five features and discard their physical relevance. Instead, it retains geometry through deterministic physical quantities and bounds.

The empirical ablation on pages 9–11 supports the motivation:

- Dense-LQ: 260.76 s, 19/20 Los Angeles collapses.
- Deconf-Dense-LQ: 197.91 s, 4/20 collapses.
- CFCMT-LQ: 159.48 s, 1/20 collapse.

The reduction associated with the first architectural change is substantial.

**P1-1 — The 48-feature union and parent-set cardinalities need an explicit overlap accounting.**

Locations:

- Section IV-A.
- Table I, page 4.
- Figure 2(a), page 5.

The manuscript specifies:

$$
|\mathcal M_{1a}|=28,\quad
|\mathcal M_{1b}|=16,\quad
|\mathcal M_2|=15,
$$

while reporting a 48-feature deconfounded union and nine shared features between the first two mechanisms.

But:

$$
28+16+15-9=50.
$$

Consequently, the stated nine-feature overlap alone cannot explain the reported 48-feature union.

There may be additional overlaps involving $\mathcal M_2$, but these are not sufficiently documented.

**Required correction:** Add a compact overlap accounting, ideally specifying the pairwise and triple intersections:

$$
|\mathcal M_{1a}\cap\mathcal M_{1b}|,\quad
|\mathcal M_{1a}\cap\mathcal M_2|,\quad
|\mathcal M_{1b}\cap\mathcal M_2|,
$$

and, if applicable,

$$
|\mathcal M_{1a}\cap\mathcal M_{1b}\cap\mathcal M_2|.
$$

This is not a cosmetic issue. The exact parent structure is part of the claimed methodological contribution.

### **1.3 Causal mechanism factorization**

**Assessment: Conceptually convincing, but causal terminology must remain carefully bounded.**

The division into:

- $\mathcal M_{1a}$: halted queue buildup;
- $\mathcal M_{1b}$: moving demand;
- $\mathcal M_2$: downstream occupancy;

is physically interpretable.

The shared core between halted and moving mechanisms is also reasonable because both depend on temporal and arrival information.

The strongest aspect is that the architecture encodes different physical processes rather than merely partitioning features arbitrarily.

However, Section VI correctly acknowledges:

> "not a statistically identified structural causal model recovered from data."

Keep this qualification.

The parent sets are knowledge-guided causal-mechanism specifications, not experimentally identified causal graphs. The term *causal-factored* is defensible if the manuscript consistently explains this distinction.

Do not upgrade the contribution into causal identification or causal discovery.

### **1.4 Joint physical sandwich projection**

**Assessment: Mathematically strong. Accept with minor clarification.**

Equations (11)–(14), Section IV-B, are one of the manuscript's strongest technical components.

The important feature is that the projection is coupled rather than independently clipping halted and moving counts.

The sequence is:

1. Reserve lane capacity for observed moving CVs.
2. Project halted demand.
3. Recompute the remaining capacity.
4. Project moving demand.
5. Enforce the downstream occupancy interval.

The resulting constraint is:

$$
\hat h_\ell+\hat m_\ell\le C_\ell.
$$

Theorem 1 establishes three properties:

- Observed-CV consistency.
- Joint storage feasibility.
- Conditional error non-expansiveness.

I independently examined the proof in Appendix A, including the two cases for moving-demand contraction.

The argument is mathematically sound under its explicitly stated feasibility and ground-truth-box assumptions.

In particular, the moving-demand proof is stronger than simply asserting that clipping is non-expansive: it accounts for the dependence of the moving-demand upper bound on the projected halted estimate.

**One qualification should be made more prominent.**

Theorem 1 does not establish that the physical lower bounds are always feasible:

$$
\underline h_\ell+\underline m_\ell\le C_\ell.
$$

The theorem explicitly conditions joint feasibility on this condition. The paper should distinguish unconditional observed-CV consistency from conditional joint storage feasibility.

The current text does this mathematically, but Figure 1's broad presentation of deterministic feasibility could be interpreted as unconditional.

I recommend adding a short qualification to the figure caption or Section IV-B.

### **1.5 Analytical Max-Pressure coupling**

Important theoretical finding

**P1-2 — Theorem 3 does not currently establish the stability bound for the implemented Max-Pressure controller.**

This is the most important mathematical issue in the manuscript.

The problem is not the algebraic derivation of the Lyapunov drift itself. The problem is the transition between the pressure objective used in Theorem 2 and the pressure objective used in Theorem 3.

Consider the implemented controller in equation (15), Section IV-C:

$$
P_i(a;\hat q)
=
\sum_{\ell\in G_i(a)}
\left(
\hat q_{\mathrm{eff},\ell}
-
\hat q_{\mathrm{down}}(\ell,a)
\right).
$$

The controller selects:

$$
\hat a_i
=
\arg\max_{a\in\mathcal A_i}
P_i(a;\hat q).
$$

Theorem 2 establishes action-margin preservation and pressure regret for this objective.

However, Theorem 3 introduces a different pressure function:

$$
W_i(a_i;x)
=
\sum_{\ell\in G_i(a_i)}
s_\ell(a_i)x_\ell
-
\sum_{\ell\in G_i(a_i)}
\sum_k r_{\ell k}x_k,
$$

where the second term is written equivalently through the routing-weighted pressure definition in the manuscript.

The essential distinction is that $W_i$ is service-rate- and routing-weighted, whereas $P_i$ is the effective-demand pressure used by the actual implementation.

Now inspect Appendix A:

- Lines 704–712 prove regret for $P_i$.
- Lines 738–743 establish a sensitivity bound for $W_i$.
- Line 744 then states:

> "Applying the pressure-regret inequality (19) of Theorem 2 to $W_i(\cdot;x(t))$"

This substitution is not justified by Theorem 2.

Theorem 2 establishes:

$$
P_i(\hat a_i;q^\star)
\ge
P_i(a_i^\star;q^\star)-2\epsilon_i.
$$

It does not establish:

$$
W_i(\hat a_i;x)
\ge
W_i(a_i^\star;x)-4s_{\max}G_i\epsilon.
$$

The latter requires a regret result for the same weighted objective $W_i$, or a proof connecting the two objectives.

This is not merely a notation issue.

The phase maximizing an unweighted pressure need not maximize a service-rate-weighted pressure when saturation rates differ across movements.

Consequently, the following chain is currently incomplete:

$$
\text{Theorem 2}
\rightarrow
\text{Theorem 3}
\rightarrow
\text{stability of deployed controller}.
$$

**Recommended resolution — without new simulations:**

There are two defensible options.

**Option A (preferred):** Retain the implemented controller as the primary method, and derive the Lyapunov bound using its actual phase-selection objective. This requires establishing an appropriate comparison between the selected phase and the stabilizing phase under the service-rate-weighted network pressure.

If the existing assumptions cannot support that comparison, introduce an explicit bounded implementation-to-theoretical-pressure discrepancy.

**Option B:** State Theorem 3 for a separate service-rate-weighted Max-Pressure controller and explicitly identify it as a theoretical reference controller rather than the implemented CFCMT-LQ deployment law.

Do not retain the current implication that Theorem 3 directly proves the stability properties of the implemented equation (15).

This is the one finding I would insist on closing before submission.

### **1.6 Theorem 2 and action-margin preservation**

**Assessment: Mathematically sound, subject to the stated pressure-error definition.**

Appendix A, lines 697–712, correctly applies the triangle inequality:

$$
0\le
P_i(a_i^\star;q^\star)
-
P_i(\hat a_i;q^\star)
\le 2\epsilon_i.
$$

The sufficient condition

$$
\epsilon_i<\frac{\gamma_i}{2}
$$

is also correct for preserving a unique optimal action.

Two qualifications:

1. The result is a single-decision guarantee, not a guarantee that the entire closed-loop trajectory remains identical to Oracle-MP.
2. The pressure-error bound is defined over feasible phases. It should not be described as an unconditional guarantee of network-level operational equivalence.

The manuscript generally respects these distinctions. Preserve that restraint.

### **1.7 Optional Red-Gated Empirical-Bayes calibration**

**Assessment: Good engineering design, appropriately secondary.**

Section IV-D and Algorithm 1 provide a reasonable adaptation mechanism.

The two safeguards are particularly useful:

- 5% relative OOF improvement admission gate.
- Active-red gating for positive halted-queue bias.

The identity-preserving initialization,

$$
(\alpha_k,\beta_k)=(1,0),
$$

is important because it makes the zero-shot estimator the default rather than forcing adaptation.

I also appreciate the transparency regarding the maximally shrunk outer-fold halted proxy used under the two-adaptation-seed constraint.

That implementation detail should remain disclosed.

One terminology recommendation: call this a *regularized empirical-Bayes-inspired affine calibration* unless the manuscript supplies a fuller probabilistic derivation of the prior and posterior. The current ridge-shrinkage formulation is clear, but the term Empirical-Bayes can imply more formal probabilistic modeling than equations (16) demonstrate.

## **Referee 2 — Empirical Rigor, Statistics and Claim Boundaries**

**Overall assessment: Strong experimental honesty; several claims should be more carefully distinguished.**

### **2.1 Pre-registered 20-seed hierarchy**

**Assessment: A major strength of the manuscript.**

The structure across Tables II, IV and V is unusually transparent.

I specifically checked the presentation of the three families.

| Statistical component | Manuscript treatment | Assessment |
| --- | --- | --- |
| Family 1: three-city, n=20 | Eight comparisons; Holm-adjusted results | Appropriate |
| Family 2: frozen DRL, n=10 | Both comparisons reported | Appropriate |
| Family 3: Los Angeles, n=20 | Six superiority tests and four NI checks | Appropriate |
| Cohort A | Legacy benchmark seeds 1–10 | Clearly identified |
| Cohort B | Unseen seeds 11–20 | Clearly separated |
| Per-city analyses | Explicitly exploratory | Appropriate |
| Wilcoxon analyses | Explicitly exploratory | Appropriate |

The most important positive observation is that the manuscript does not quietly remove the unsuccessful tests.

In particular, Family 3 reports:

- Six superiority tests, all Holm-adjusted $p=1.0000$.
- Four pre-registered $+5.0$-s non-inferiority checks, all failing.

This is exactly the kind of transparency expected from a serious IEEE journal submission.

**Do not weaken this disclosure in subsequent editing.**

### **2.2 Los Angeles: the manuscript handles the central statistical difficulty correctly**

The paper recognizes that arithmetic means are heavily influenced by occasional arterial collapse.

The observed comparison is:

| Controller | LA collapse |
| --- | --- |
| Oracle-MP | 0/20 |
| CFCMT-LQ, zero-shot MP | 1/20 |
| Cons-MP | 3/20 |
| Deconf-Dense-LQ | 4/20 |
| Dense-LQ | 19/20 |
| Target-Only | 20/20 |

The paper does not interpret the 1/20 result as proof of statistical superiority in LA.

This is correct.

I particularly support the wording in Section VI:

> "lower observed collapse incidence—rather than statistically established mean superiority or non-inferiority on that corridor."

That sentence should remain essentially unchanged.

**Minor recommendation:** Distinguish collapse frequency from collapse probability.

With 20 seeds, 1/20 is an observed frequency. It is not a sufficiently precise estimate of the underlying probability to justify strong population-level claims.

The current language mostly respects this distinction.

### **2.3 Cohort B unseen replication**

**Assessment: Convincing supporting evidence, correctly separated from the original confirmation cohort.**

The 10-seed replication results are encouraging:

- 0/10 Los Angeles collapses.
- Six of eight Holm-adjusted waiting-time comparisons significant.
- Cons-SAGP is borderline at $p=0.0520$.
- Source-Placebo is not significant at $p=0.1171$.

The manuscript correctly avoids saying that all eight comparisons are significant.

One wording refinement:

Instead of repeatedly calling Cohort B a completely independent replication, prefer:

"pre-registered replication on a disjoint held-out seed cohort."

This communicates what is actually independent: the evaluation seeds, not the underlying cities, simulation platform, model architecture, or source training bank.

### **2.4 Exploratory per-city and Wilcoxon analyses**

**Assessment: Appropriate separation of confirmatory and exploratory evidence.**

Table V and Section V-C make an important distinction:

- Arithmetic-mean block sign-flip tests are the pre-registered primary estimand.
- Per-city tests provide geographic diagnostics.
- Wilcoxon signed-rank tests provide complementary rank-based evidence.

The 5/8 Wilcoxon significance result should not replace the Family 1 result of 2/8 significant comparisons.

The current manuscript correctly presents both.

There is one technical presentation improvement.

The paper describes the Wilcoxon analysis as a paired-index analysis. Please explicitly define the pairing unit and explain how scenario averaging and seed pairing are handled.

This is particularly important because the Jinan observations include three regimes and Salt Lake includes two corridors.

A single sentence would suffice.

### **2.5 Near-factorial ablation**

**Assessment: One of the paper's strongest empirical sections.**

Figure 4(a), page 11, and the accompanying Section V-D provide a useful mechanism-level explanation.

Empirically supported sequence

**Dense-LQ — 53 features**

# **260.76 s**

19/20 LA collapses

Geometry deconfounding: −62.85 s

**Deconf-Dense-LQ — 48 features**

# **197.91 s**

4/20 LA collapses

Causal mechanism factoring: −38.44 s

**CFCMT-LQ — factored mechanisms**

# **159.48 s**

1/20 LA collapse

The manuscript also explicitly acknowledges that the second transition is not independently confirmed by the heavy-tailed Family 1 arithmetic-mean test.

This qualification is essential.

**P2-1:** The phrase "isolates the two core structural innovations" is somewhat stronger than the design warrants. This is a near-factorial ablation, not a complete factorial experiment with independently estimated interaction effects.

Prefer:

"sequentially evaluates the two structural changes under otherwise matched settings."

The existing experiments are sufficient to support the descriptive conclusions. No additional runs are necessary.

### **2.6 Experiment C: zero-shot versus few-shot**

**Assessment: Honest, but tighten the statistical interpretation.**

The central result is counterintuitive and interesting:

- Zero-shot MP: 179.26 s.
- Few-shot CFCMT-LQ, FS-30m MP: 190.99 s.
- Target-Only FS-30m MP: 249.40 s.

The Red-Gated EB layer also reduces between-draw standard deviation from 60.29 s to 18.86 s relative to Target-Only.

This supports two distinct findings:

1. The source-trained zero-shot estimator is already competitive and, in these experiments, better on average than few-shot adaptation.
2. The EB calibration reduces adaptation variability relative to target-only learning.

Do not conflate these findings.

The three adaptation draws reuse the same held-out Cohort A evaluation seeds. They are independent adaptation-log draws, not three independent sets of closed-loop test networks.

Consequently, the 3.20× SD reduction is a descriptive robustness result, not a formal population-level variance guarantee.

The paper mostly communicates this appropriately.

I recommend changing:

> "substantially stabilizes adaptation"

to:

"substantially reduces observed between-draw variability."

This is more statistically precise.

### **2.7 Experiment D: five-level penetration study**

**Assessment: Strong and valuable supporting evidence.**

The nested CV sampling design is appropriate for comparing penetration levels because the equipped population at a lower penetration remains contained within the population at a higher penetration.

The primary zero-shot MP results are particularly coherent:

$$
208.44\rightarrow179.26\rightarrow155.70
\rightarrow116.21\rightarrow103.95\text{ s}.
$$

The manuscript correctly acknowledges that:

- These are five discrete tested levels.
- The source models are penetration-matched.
- The results do not establish continuous monotonicity.
- They do not establish a general analytical bias-decomposition theorem.

This is excellent claim discipline.

One qualification should be made explicit in the abstract and conclusion: the penetration result is empirical, not a theorem.

The current wording is acceptable, but adding "empirically" would improve precision.

### **2.8 Numerical and cross-section consistency**

I checked the principal reported quantities against Tables IV–VI and the corresponding narrative.

The headline values are internally consistent:

| Quantity | Reported result |
| --- | --- |
| Zero-shot MP waiting time | 159.48 s |
| Zero-shot MP vehicle-hours | 490.62 veh-h |
| Completion | 86.79% |
| LA collapses | 1/20 |
| Cohort B significant waiting comparisons | 6/8 |
| Penetration at 5% | 208.44 s |
| Penetration at 100% | 103.95 s |
| Oracle-MP at 100% | 101.63 s |

There is one important distinction worth preserving in every headline statement:

The 159.48-s result is the best reported **zero-shot** result, not the best result across every CFCMT-LQ configuration. FS-60m MP reports 159.33 s and 490.46 veh-h in Table IV.

The current abstract correctly uses "leading zero-shot," so this is not a factual error. Avoid shortening that phrase to "best overall."

## **Referee 3 — Narrative Cohesion, De-AI and Code-Agent-Scar Inspection**

**Overall assessment: The manuscript reads like a genuine technical research paper, not an audit report. There is still room for editorial tightening.**

### **3.1 AI-style and engineering-language inspection**

Generally clean

I did not find obvious conversational AI expressions such as:

- "It is worth noting that..."
- "In this rapidly evolving landscape..."
- "This groundbreaking framework..."
- "Comprehensive experiments demonstrate..."
- "The proposed innovative approach..."

Nor did I find leaked references to Codex, Gemini, agents, automated code reviews, patch rounds, commit hashes, or internal engineering workflows.

That is good.

The paper uses conventional technical academic language.

However, some expressions are unnecessarily promotional or mechanically repetitive.

| Current expression | Recommendation |
| --- | --- |
| "two subtle failure modes uncovered in our multi-city study" | "two failure modes observed in the multi-city evaluation" |
| "three headline properties" | "three findings" |
| "The most important positive observation" (not in manuscript; avoid introducing similar language) | Use direct scientific statements |
| "zero-hyperparameter analytical Max-Pressure" | "analytical Max-Pressure without target-city parameter tuning" |
| "city-identifying" / "city-fingerprinting" used repeatedly | Standardize on "static geometry features" after first definition |
| "strictly from 16 passive source simulation hours" | "using 16 h of passive source simulations" |

The most important improvement is to replace unnecessarily absolute terminology with precise operational descriptions.

### **3.2 Synonym drift**

**P2-2 — Standardize the terminology.**

The manuscript uses several overlapping expressions:

- latent state transfer;
- latent queue transfer;
- physical state transfer;
- lane-level state estimation;
- effective demand estimation;
- queue reconstruction.

These terms are not interchangeable.

I recommend the following vocabulary:

| Concept | Preferred term |
| --- | --- |
| Overall framework | CFCMT-LQ |
| Transferred representation | Latent lane state |
| Three predicted quantities | Halted queue, moving demand, downstream occupancy |
| Combined control quantity | Effective lane demand |
| Learning stage | Residual estimation |
| Physical constraint stage | Joint sandwich projection |
| Final action selection | Analytical Max-Pressure control |

Use "queue estimation" when specifically referring to halted queues, not as a universal name for all three latent quantities.

### **3.3 Introduction: reduce repetition**

Pages 1–2 contain the same conceptual sequence several times:

1. Direct policy transfer is brittle.
2. Latent physical states transfer more naturally.
3. Static geometry creates domain fingerprinting.
4. Mechanism factoring improves robustness.
5. Physical projection supports analytical control.

These points are all necessary, but the Introduction could be more economical.

In particular:

- The third paragraph establishes the conceptual principle.
- The fourth identifies the two failure modes.
- The fifth restates the complete solution.
- The contribution list repeats much of the fifth paragraph.

I would retain all four structural elements but reduce the repetition.

**Estimated saving: 0.3–0.5 pages.**

### **3.4 Section IV: Methodology**

The methodological exposition is generally well structured.

The order is appropriate:

- Physical anchors.
- Parent factorization.
- Residual learners.
- Projection.
- Analytical control.
- Optional adaptation.
- Theoretical properties.

The weakest narrative transition is between Section IV-C and IV-E.

The manuscript introduces the implemented pressure objective and then presents theoretical properties that eventually use a different network pressure objective.

This is primarily the P1 theoretical issue identified above, but it is also a narrative cohesion problem.

Resolve the mathematical connection before polishing the prose.

### **3.5 Section V: Results**

The results section is comprehensive, but occasionally reads like a sequence of experiment handoff summaries.

For example, the discussion of Family 1, Cohort B, and exploratory results repeats some of the same conclusions subsequently repeated in Section VI.

A better structure would be:

- Section V: what the experiments show.
- Section VI: what those results mean, what they do not establish, and what the deployment implications are.

Avoid repeating all headline numbers in both sections.

**Estimated saving: 0.3–0.5 pages.**

### **3.6 Discussion and Conclusion**

Section VI is scientifically mature, particularly its treatment of Los Angeles bistability.

I would not substantially shorten the limitations.

The five stated boundaries are relevant to the paper's credibility.

The conclusion, however, repeats nearly every contribution and headline result. It could be shortened by approximately 25–30% without losing substance.

**Estimated saving: 0.2 pages.**

### **3.7 Is reducing 15 pages to 13–14 pages worthwhile?**

My recommendation is **14 pages rather than forcing 13**.

**Suggested editorial budget**

| Location | Potential saving |
| --- | --- |
| Introduction | 0.3–0.5 pages |
| Results narrative | 0.3–0.5 pages |
| Discussion/conclusion | 0.2 pages |
| Redundant transitions | 0.1–0.2 pages |
| **Total** | **0.9–1.4 pages** |

Do not achieve this by:

- Removing the failed NI results.
- Compressing Appendix A until the mathematics becomes unreadable.
- Removing the Cohort B results.
- Eliminating the penetration study.
- Shrinking figure and table fonts.

A 14-page paper with readable evidence is preferable to a 13-page paper with compromised legibility.

# **Part II. Senior Associate Editor — Integrated Editorial Decision**

## **2.1 Overall contribution assessment**

The paper has a coherent contribution, and its strongest novelty is the combination of three elements rather than any individual component.

| Contribution | Editorial assessment |
| --- | --- |
| Physical latent-state transfer instead of policy transfer | Strong conceptual positioning |
| Static-geometry deconfounding | Important and empirically supported |
| Mechanism-specific parent factorization | Interesting methodological contribution |
| Joint sandwich projection | Strong mathematical contribution |
| Analytical Max-Pressure integration | Appropriate and practically meaningful |
| Red-Gated EB adaptation | Useful secondary contribution |
| Multi-city 20-seed evaluation | Strong experimental program |
| Unseen Cohort B replication | Valuable independent-seed evidence |
| Five-level penetration evaluation | Useful additional evidence |

The paper's central scientific proposition is credible:

**Cross-city traffic-control generalization can benefit from transferring a physically interpretable latent-state estimator rather than transferring a topology-dependent control policy.**

The ablation results provide an especially useful empirical decomposition of the improvements.

However, the paper currently has an important gap between its mathematical guarantees and its implemented control law.

That distinction must be resolved before the paper can claim that its theoretical results fully support its deployed architecture.

## **2.2 Consolidated revision priorities**

2 important revisions

| ID | Finding | Priority | Required action |
| --- | --- | --- | --- |
| P1-1 | 48-feature union versus 28/16/15 parent-set overlap accounting | P1 | Specify complete feature-set intersections |
| P1-2 | Theorem 3 uses a different pressure objective from Theorem 2 and the deployed controller | P1 | Repair the theoretical connection or narrow Theorem 3's scope |

Editorial and presentation revisions

| ID | Finding | Priority | Required action |
| --- | --- | --- | --- |
| P2-1 | Near-factorial ablation wording | P2 | Avoid implying complete factorial identification |
| P2-2 | Terminology drift | P2 | Standardize latent-state and queue terminology |
| P2-3 | Empirical-Bayes terminology | P2 | Clarify the probabilistic interpretation |
| P2-4 | Appendix A orphan heading | P2 | Start Appendix A cleanly on the following page |
| P2-5 | Manuscript metadata placeholders | P2 | Remove or replace the XX and DOI placeholders as appropriate for submission |
| P2-6 | Dense tables and diagram typography | P2 | Improve full-width readability |
| P2-7 | Redundant narrative | P2 | Tighten Introduction, Results, and Conclusion |

There are no findings requiring new simulation experiments.

# **Part III. Production Layout Inspector**

**Overall assessment: Good two-column composition, with several production-level refinements needed.**

I inspected the complete 15-page PDF and the rendered versions of all six figures and six tables.

## **3.1 Page-by-page inspection**

| PDF page | Contents | Assessment |
| --- | --- | --- |
| 1 | Title, authors, abstract, Introduction | Good; metadata placeholders remain |
| 2 | Figure 1, Introduction | Good composition; diagram text small |
| 3 | Related Work, Problem Formulation | Clean |
| 4 | Problem Formulation, Table I | Table needs clearer feature accounting |
| 5 | Figure 2, methodology | Good; small internal labels |
| 6 | Projection, Algorithm 1, Theorems 1–2 | Dense but acceptable |
| 7 | Theorem 3, Table II, experimental setup | Dense; theoretical transition needs correction |
| 8 | Table III, main results | Good |
| 9 | Table IV, Figure 3 | Dense but coherent |
| 10 | Table V, statistical inference | Table is particularly small |
| 11 | Figures 4–5 | Good overall; chart annotations small |
| 12 | Figure 6, Table VI, Discussion | Dense; table needs improved readability |
| 13 | Discussion, Conclusion, Appendix heading | Appendix heading is orphaned |
| 14 | Appendix A proofs, References | Good mathematical presentation |
| 15 | References | Clean; no obvious clipping |

## **3.2 Figures**

No critical graphical defects identified

**Figure 1 — Page 2**

The four-stage conceptual structure is effective.

The diagram communicates the architecture in the correct order.

Minor issue: several internal mathematical labels and explanatory lines are too small at ordinary two-column reading scale.

Recommendation: enlarge internal typography, even if that means simplifying some explanatory text.

**Figure 2 — Page 5**

The left panel communicates the 53 → 48 → 28/16/15 factorization well.

The right panel makes the three-city estimation comparison easy to understand.

The numerical annotations are somewhat small but there is no apparent clipping or overlapping bars.

The feature-overlap ambiguity discussed under P1-1 should also be corrected in this figure.

**Figure 3 — Page 9**

This is an important figure because it shows the LA heavy-tailed behavior rather than concealing it.

The separation between Cohort A and Cohort B is useful.

The collapse markers are visually distinguishable.

Minor improvement: increase the size of the smallest legend and axis labels.

**Figure 4 — Page 11**

This is one of the strongest visual presentations in the paper.

The left panel explains the two sequential architectural changes. The right panel displays replication effect sizes and confidence intervals.

The main concern is small annotation text, not graphical correctness.

**Figure 5 — Page 11**

The adaptation-draw comparison is informative.

The 3.20× variability reduction is immediately visible.

The individual draws and zero-shot reference lines make the distinction between average performance and adaptation variability understandable.

No critical overlap identified.

**Figure 6 — Page 12**

The four-panel penetration response is appropriate.

The five penetration levels are easy to distinguish, and the Oracle-MP reference is useful.

The sparse-CV shading is helpful.

No material clipping or axis misalignment identified.

## **3.3 Tables**

| Table | Page | Assessment |
| --- | --- | --- |
| I — Mechanism specification | 4 | Needs feature-overlap clarification |
| II — Simulation protocol | 7 | Dense but readable |
| III — Offline estimation | 8 | Good |
| IV — Closed-loop performance | 9 | Small typography |
| V — Statistical inference | 10 | Most problematic readability |
| VI — Adaptation and penetration | 12 | Small typography |

**Table V deserves particular attention.**

It contains the most important statistical evidence, but it also has the highest information density.

At 150 DPI, several entries require zooming to read comfortably. This is not a data-integrity defect, but it weakens the presentation of the paper's most important statistical claims.

I recommend:

- Slightly increasing the table's minimum font size.
- Improving spacing between the four statistical sections.
- Keeping the complete Family 3 failed NI results.
- Avoiding removal of the Cohort B non-significant comparisons.

Do not sacrifice statistical transparency to make the table smaller.

## **3.4 Page breaks and production details**

**P2-4 — Orphaned Appendix A heading**

PDF page 13 ends with:

"APPENDIX A — PROOFS OF THEOREMS 1–3"

The actual proof begins on page 14.

This is an avoidable page-break defect.

Start Appendix A on page 14 with its heading and first proof together.

**P2-5 — IEEE metadata placeholders**

In `main.tex`:

- Line 42: `Manuscript received XX XX, 2026; revised XX XX, 2026; accepted XX XX, 2026.`
- Line 46: `Digital Object Identifier XXXXXXXXXXXXXXXXXXXX`

These placeholders appear on PDF page 1.

For the author-submitted manuscript, remove these production-only fields or use the appropriate IEEE submission-template conventions. They should not appear as unresolved metadata in the final publication-ready version.

**Other layout observations**

- No obvious clipped margins.
- No major overlapping figure labels or arrows.
- No apparent table overflow.
- No conspicuous orphaned subsection headings elsewhere.
- References are consistently formatted overall.
- Two-column alignment is generally good.

The 15-page PDF is visually coherent. It does not require a complete layout redesign.

# **Part IV. Final Recommendations and Submission Strategy**

## **4.1 What must change before submission?**

I would impose the following closure sequence.

Gate 1 — Mandatory

**Mathematical consistency**

Resolve P1-2. Theorem 3 must be mathematically connected to the actual deployed controller, or explicitly scoped to a different controller.

Gate 2 — Mandatory

**Feature-set reproducibility**

Resolve P1-1. Supply the exact overlap accounting for the three causal parent sets.

Gate 3 — Editorial

**Scientific language and statistical precision**

Apply the P2 terminology changes without weakening the experimental disclosures.

Gate 4 — Production

**Final PDF cleanup**

Correct the orphaned Appendix heading, metadata placeholders, and table readability.

## **4.2 What should absolutely remain unchanged?**

I would explicitly protect the following elements:

1. The distinction between latent-state transfer and policy transfer.
2. The five-feature geometry deconfounding design.
3. The three-mechanism architecture.
4. The coupled sandwich projection.
5. The complete 20-seed confirmatory hierarchy.
6. The failed Los Angeles NI results.
7. The disjoint Cohort B replication.
8. The near-factorial ablation.
9. The three-draw adaptation experiment.
10. The five-level nested penetration experiment.

These are the elements that make this paper more than a routine traffic-control simulation study.

In particular, do not rewrite the paper to make zero-shot performance appear universally superior. The current statistical honesty is an asset.

## **4.3 Should the authors run additional simulations?**

**No.**

I see no justification for reopening the frozen 5,520-run experimental program.

The identified blockers are primarily mathematical and documentary:

- Theorem 3 needs a valid connection to the implemented controller.
- The parent-set overlap needs to be documented.
- The existing experimental claims need precise wording.

None inherently requires another SUMO experiment.

If the theoretical correction cannot be established from the existing assumptions, narrow the theorem rather than generating new experiments to compensate for a mathematical gap.

## **4.4 Final Associate Editor judgment**

Major revision

This manuscript has a credible and potentially publishable methodological contribution for IEEE TVT.

Its strongest features are:

- A clear physical-state-transfer proposition.
- A well-motivated separation of geometry and dynamic residual information.
- A meaningful coupled physical projection.
- An extensive multi-city experimental program.
- Unusually transparent reporting of unsuccessful confirmatory tests.

Its principal weakness is the current disconnect between the unweighted pressure objective used by the deployed controller and the service-rate-weighted pressure objective used in the Lyapunov argument.

That is a real theoretical issue, not an editorial preference.

Once this is repaired, and the parent-set accounting is made reproducible, I would expect the manuscript to be substantially closer to a defensible IEEE TVT submission.

**My recommendation is to preserve the scientific architecture and experimental results, make a bounded theoretical correction, and then perform one final production pass.**

I would not redesign the method, introduce another learning architecture, or pursue additional experiments.

# **Final Convergence Summary**

纯文本

`P0_COUNT: 0
P1_COUNT: 2
P2_COUNT: 7
NEW_DIRECTION: false
DISAGREEMENT: aligned
GOAL_ACHIEVED: false
VERDICT: major_revision`

# Manuscript Blueprint & Acceptance Contract (IEEE TVT)

## 1. Title & Venue Alignment
- **Target Venue**: *IEEE Transactions on Vehicular Technology* (preserving co-author Haoming Li's exact `IEEEtran` journal template, author block, affiliations, grants, and zero-arXiv bibliography discipline).
- **Title**: *Causal-Factored Latent Queue Transfer for Zero-Shot Cross-City Traffic Signal Control Under Sparse Connected-Vehicle Observation*
- **Running Header**: `Zhang et al.: Causal-Factored Latent Queue Transfer for Zero-Shot Cross-City Traffic Signal Control`
- **Primary Contribution Statement (One-Sentence Test)**: By transferring deconfounded, causally factored lane-level physical state residuals (halted queues, moving demand, and downstream occupancy) rather than topology-coupled signal policies — and enforcing joint observed-CV/storage feasibility before analytical Max-Pressure control — `CFCMT-LQ` enables zero-target-label cross-city signal control from 16 passive source simulation hours, slashing arterial collapse incidence to 5% (1/20) and achieving monotonic waiting-time reduction across 5%–100% CV penetration.

## 2. Section & Asset Blueprint (Target: ~13–14 IEEE TVT Pages All-Inclusive)

- **Abstract** (~215 words, Farquhar 5-part flow): Problem -> Policy-transfer failure under sparse CV -> `CFCMT-LQ` architecture (3 deconfounded causal mechanisms + joint sandwich projection + zero-hyperparameter Max-Pressure + optional Red-Gated EB) -> 5,520 distinct SUMO 1.22.0 runs across LA, Jinan, Salt Lake -> calibrated quantitative headline (`159.48 s`, `490.62 veh-h`, `86.79%` comp, `1/20` LA collapse; `260.76 -> 197.91 -> 159.48 s` ablation; `6/8` Cohort B replication; `208.44 -> 103.95 s` across 5%–100% CV).
- **Section I. Introduction**: Sparse CV V2I challenge -> why policy/DRL transfer and raw geometry regression break across cities -> core physical-state transfer insight -> Fig. 1 (`fig1_framework.pdf`) -> 3 falsifiable contribution bullets -> roadmap.
- **Section II. Related Work**: (A) Partial-CV queue estimation & V2I signal control; (B) Analytical Max-Pressure & spillback stabilization; (C) Cross-city TSC transfer & causal representation learning.
- **Section III. Problem Formulation and Partial-CV Observation Model**: (A) Deterministic nested CV sampling (`blake2b` hash) & 1-Hz causal shockwave/conservation observer (preserving exact equations from Haoming Li's Section III-A); (B) Cross-city latent state transfer objective & static-geometry confounding diagnosis.
- **Section IV. Methodology (`CFCMT-LQ`)**:
  - (A) Physical Anchors & Three Deconfounded Causal Mechanisms ($\mathcal{M}_{1a}, \mathcal{M}_{1b}, \mathcal{M}_2$; Table II + Fig. 2 parent graph; 28/16/15 parents vs 48/53 dense; passive domain-balanced source training over 16 sim-hours);
  - (B) Joint Physical Sandwich Projection & Effective Lane Demand Reconstruction;
  - (C) Universal Analytical Pressure Control (`MP` primary, `GP`, `SAGP`, transparent non-incoming exit conversion note);
  - (D) Optional Red-Gated Empirical-Bayes Few-Shot Calibration (ridge shrinkage around $(1,0)$, 5% relative OOF admission gate, active-red bias gating, transparent two-seed moving OOF proxy note) + Algorithm 1;
  - (E) Theoretical Guarantees: **Theorem 1** (Joint Physical Feasibility & Error Non-Expansiveness), **Theorem 2** (Effective-Demand Lipschitz Bound, Exact Action-Margin Preservation & Pressure Regret), **Theorem 3** (Practical Lyapunov Drift Bound Under Bounded Queue Estimation Error) + Operational Scope Remark.
- **Section V. Experimental Evaluation**:
  - (A) Multi-City Benchmark, Pre-Registered 20-Seed Protocol & Baselines (Table I);
  - (B) Offline Physical State Estimation Accuracy Across Three Target Cities (Table III);
  - (C) Main 20-Seed Closed-Loop Results & Complete Statistical Inference (Table IV headline 18–20 major policies + Table V complete Families 1–3, Cohorts A & B, and clearly separated exploratory per-city Holm & 8-pair Holm Wilcoxon; Fig. 4 LA bistable seed distributions);
  - (D) Near-Factorial Architectural Ablation: Geometry Deconfounding vs. Causal Mechanism Factoring (Fig. 3);
  - (E) Multi-Draw Adaptation Robustness: Zero-Shot vs. Optional Red-Gated EB (Experiment C; Table VI Part A + Fig. 6);
  - (F) Penetration-Rate Response Across 5%–100% CV (Experiment D; Table VI Part B + Fig. 5);
  - (G) Offline Data-Collection Cost & Inference Complexity (16 passive source sim-hours, zero prefix branching).
- **Section VI. Discussion and Limitations**: (1) Heavy-tailed LA bistability & operational robustness interpretation; (2) Zero-shot primary deployment vs. optional bounded EB calibration; (3) Practical assumptions & methodological caveats (known $p_{\mathrm{CV}}$, penetration-matched training in Exp D, two-seed moving OOF proxy, non-incoming exit conversion, point-queue vs finite-storage theory boundary).
- **Section VII. Conclusion**.
- **Appendix A. Proofs of Theorems 1–3** (complete, line-by-line verified proofs).
- **References** (100% verified peer-reviewed IEEE TVT BibTeX, zero arXiv preprints).

## 3. Six Reproducible Vector Figures (Generated Directly From Sealed JSON Receipts)
1. `fig1_framework.pdf` — Overall `CFCMT-LQ` end-to-end architecture (Channel B vector diagram).
2. `fig2_causal_parents.pdf` — Mechanism-specific causal parent graph & feature-deconfounding structure (53 -> 48 -> 28/16/15, highlighting shared vs distinct physical variables and excluded static geometry).
3. `fig3_ablation_ladder.pdf` — 3-step near-factorial ablation ladder (`Dense-LQ 260.76s [19/20]` -> `Deconf-Dense-LQ 197.91s [4/20]` -> `CFCMT-LQ B=0 MP 159.48s [1/20]`) + Cohort B unseen replication (`6/8` Holm significant) paired savings panel.
4. `fig4_seed_distributions.pdf` — 20-seed per-city waiting-time & LA collapse-regime distributions (explicitly visualizing LA's heavy-tailed bistability `486.6–2,219.1 s` vs non-collapsing cluster, Jinan 20/20 wins, Salt Lake 20 seeds).
5. `fig5_penetration_curve.pdf` — 5-level nested CV penetration curve (`5%–100%`) across all 3 cities + 3-city equal-weight composite vs `Oracle-MP` ceiling (`101.63 s`).
6. `fig6_adaptation_draws.pdf` — Experiment C 3-draw robustness (`B=0` reference line vs `FS-30m MP`, `FS-60m SAGP`, `Target-Only MP/SAGP`: per-draw points, mean ± SD, and LA collapse counts `/30`).

## 4. Mandatory 10-Row Claim Boundary Acceptance Contract
Every single draft and revision MUST satisfy ALL 10 boundaries from `03_web_diagnosis.md`:
1. Causal mechanism -> *"causal-factored physical mechanism architecture"* (NEVER *"fully identified causal model"*).
2. Transfer -> *"zero-target-label cross-city transfer"* (NEVER *"universal cross-city generalization"*).
3. LA performance -> *"lowest observed non-oracle collapse frequency (1/20 = 5% vs 10%–100%)"* (NEVER *"statistically significant LA superiority"* or *"LA non-inferiority established"*).
4. LA safety -> *"lower observed collapse incidence"* (NEVER *"guaranteed zero gridlock"*).
5. Statistical inference -> Explicitly report `2/8` Family-1, `0/2` Family-2, `0/6` Family-3 superiority, `0/4` LA `+5 s` NI checks; separate Cohort B (`6/8`) as registered unseen replication and per-city Holm (`8/8` Jinan, `6/8` Salt Lake) & 8-pair Holm Wilcoxon (`5/8`) as exploratory complementary estimands.
6. Few-shot -> *"optional bounded calibration layer with 3.20x lower between-draw SD than matched Target-Only"* (NEVER claim few-shot beats zero-shot overall).
7. Penetration -> *"monotonic improvement across the five evaluated penetration levels (penetration-matched training)"* (NEVER claim continuous monotonicity theorem, zero-retraining sweep, or unmeasured offline bias convergence).
8. Oracle -> *"approaches full-state Oracle-MP at 100% CV (+2.32 s for zero-shot MP, +0.35 s for FS-60m SAGP)"* (NEVER *"matches Oracle under all conditions"*).
9. Stability -> Theorem 3 is a practical Lyapunov drift bound conditioned on bounded estimation error $\bar{\epsilon}$ under the point-queue model (NEVER unconditional stability; Theorem 1 is state feasibility, NEVER no-gridlock guarantee).
10. Compute & caveats -> Report 16 passive source simulation hours for the primary 10% fit (NOT *"82.6x overall computational speedup"*); transparently disclose the two-seed moving OOF proxy and non-incoming downstream exit-conversion difference.

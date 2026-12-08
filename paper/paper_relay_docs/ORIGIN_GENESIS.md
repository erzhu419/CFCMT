# Origin Genesis & First-Principles Intellectual Spark Chain (`CFCMT-LQ`)

## 1. Core First-Principles Thesis (Excavated From Original Project Roots)

- **Provenance**: `md/Zero_Shot_and_Few_Shot_Cross_City_Causal_World_Model_Strategy.md` (`local_doc`) + `workflow/ROADMAP.md` (`local_doc`) + `workflow/03_diagnosis/batch_003_route_a_virgin_confirmation/03_web_diagnosis.md` (`chatgpt_web`).
- **Foundational Insight**: Directly transferring black-box control policies (or topology-coupled action rankers) across cities fails structurally because intersection topologies, phase cardinalities ($K_g \in \{2, 4, 8\}$), link lengths ($50\text{--}700\text{ m}$), and demand profiles vary arbitrarily from city to city. Yet *every* controlled lane in *every* city obeys the exact same local traffic-flow and sparse-probe sensing physics: Poisson vehicle arrivals, shockwave queue propagation, saturation discharge, and finite link storage.
- **Paradigm Shift**: Transfer **physically interpretable, lane-level latent traffic states** — not topology-dependent control policies — and couple those transferred physical states with a **zero-hyperparameter analytical Max-Pressure controller**.

## 2. Three High-Voltage Conceptual Sparks To Weave Into Introduction & Method Rationale

1. **Spark 1 — Why Unfactored State Estimators Still Collapse Under Cross-City Shift (Static-Geometry Domain Fingerprinting)**:
   - *Provenance*: `workflow/ROADMAP.md` + `experiments/tsc_latent_queue_transfer_20261203/lane_features.py` + `03_web_diagnosis.md`.
   - Even after switching from policy transfer to lane-level queue estimation, feeding raw static road geometry (`lane_length_m`, `speed_limit_mps`, `lane_cap`, `freeflow_tt`, `down_lane_length`) into tree-based residual models allows the learner to fingerprint source cities (e.g., 700 m Hangzhou links vs 50–115 m arterial links). Removing those five static-geometry columns from the learned residual heads — while retaining geometry strictly inside deterministic physical anchors, dimensionless ratios, and storage bounds — immediately slashes Los Angeles arterial collapses from 19/20 (95%) to 4/20 (20%) and cuts three-city waiting by 62.85 s.
2. **Spark 2 — Causal Mechanism Factoring Isolates Local Sensing Physics**:
   - *Provenance*: `md/Zero_Shot_and_Few_Shot_Cross_City_Causal_World_Model_Strategy.md` + `01_handoff.md`.
   - Even after deconfounding static geometry, a monolithic 48-feature dense residual estimator mixes halted queue accumulation, free-flow moving demand, and downstream link spillback inside every head (`197.91 s`, `4/20` LA collapses, trailing pure analytical `Cons-GP 185.29 s`). Factoring the estimator into three sparse, head-specific causal parent sets ($\mathcal{M}_{1a}$ halted queue: 28 parents; $\mathcal{M}_{1b}$ moving demand: 16 parents; $\mathcal{M}_2$ downstream occupancy: 15 parents) anchored on analytical physics cuts three-city waiting by another 38.44 s to `159.48 s` and reduces LA collapses to `1/20` (5%, matching full-state `Oracle-SAGP`).
3. **Spark 3 — Zero-Shot Physical Transfer Beats Few-Shot Adaptation on Average, While Physical Sandwiches Bound Operational Risk**:
   - *Provenance*: `01_handoff.md` + `03_web_diagnosis.md`.
   - Unlike prior counterfactual phase-ranking methods that required 1,321.74 source simulation hours of prefix branching and target-specific labeling yet suffered draw-to-draw collapse under small adaptation samples, passive lane-level supervision requires only **16 source simulation hours** (`state_restores = 0`) and achieves its strongest three-city performance in **strict zero-shot mode (`B=0`)**, with optional Red-Gated Empirical-Bayes adaptation cutting between-draw variability by `3.20x` relative to target-only learning.

## 3. Honest Separation of Guiding Intuition vs. Verified Claims

- *Conceptual motivation*: Physical-state transfer over invariant lane coordinates decoupled from analytical control.
- *Strictly calibrated verified evidence*: All quantitative claims strictly obey the 10-row Mandatory Claim Boundary Matrix in `03_web_diagnosis.md` (no overclaiming "fully identified causal model", "statistically significant LA superiority", "LA non-inferiority", "universal generalization", or "unconditional stability").

# Pre-Registered Confirmation Protocol — Route-A `CFCMT-LQ`

**Status**: FROZEN PRIOR TO ANY HELD-OUT / VIRGIN EXECUTION (`virgin_seeds_touched = False`).
**Target Venues**: *IEEE Transactions on Intelligent Transportation Systems (T-ITS)* / *Transportation Research Part C (TR-C)*.

---

## 1. Frozen Arm Hierarchy (No Post-Hoc Winner Selection)

| Role | Policy Key | Scientific Role |
| :--- | :--- | :--- |
| **Primary Theoretical Headline** | `cfcmt_lq_b0_mp` | Zero-shot (`B=0`) causal-factored & geometry-deconfounded latent queue transfer + zero-hyperparameter Varaiya Max-Pressure (`down_queue_weight = 1.0`, `down_occ_weight = 0.0`) |
| **Secondary Zero-Shot Control Law** | `cfcmt_lq_b0_sagp` | Same zero-shot estimator under Stage-0-selected `sagp_strong` (`theta=35%, gamma=0.85, down_queue_weight=0.75, down_occ_weight=0.02`) |
| **Secondary Few-Shot Adaptation** | `cfcmt_lq_fs30m_mp` | 30-min passive target Red-Gated Empirical-Bayes adaptation (`min_rel_oof_improvement = 0.05`) + pure Max-Pressure |
| **Secondary Practical Operating Config** | `cfcmt_lq_fs60m_sagp` | 60-min passive target Red-Gated Empirical-Bayes adaptation + `sagp_strong` |
| **Near-Factorial Ablation Ladder** | `dense_h2o_lq_b0_{mp,sagp}` $\to$ `deconf_dense_h2o_lq_b0_{mp,sagp}` $\to$ `cfcmt_lq_b0_{mp,sagp}` | Isolates (a) static-geometry deconfounding (`Dense` vs `Deconfounded-Dense`) and (b) 3-mechanism causal parent factoring (`Deconfounded-Dense` vs `CFCMT-LQ`) under matched capacity, anchors, sandwich bounds, and control law |
| **Matched Controls** | `cons_gp`, `maxred_cons_gp`, `cons_mp`, `cons_sagp`, `target_only_lq_fs30m_{mp,sagp}`, `source_placebo_lq_b0_{mp,sagp}`, frozen `mplight_cv_ep16` | Analytical physics baselines, target-only learning, domain-permuted placebo, and offline-to-online RL benchmark |

*Note on `*_gp` sensitivity arms*: Historical `Cons-GP` uses percentage occupancy (`[0, 100]`) under `-0.02 * o_down`, whereas frozen `_oracle_gp_phase` uses raw SUMO `[0, 1]` fractional occupancy. Consequently, `*_gp` arms are reported strictly as historical `Cons-GP` sensitivity checks, while primary claims rest on `MP` (`down_occ_weight = 0.0`, zero occupancy-unit ambiguity) and `SAGP` (`[0, 100]%` consistently across Oracle, Cons, and learned arms).

---

## 2. Frozen Held-Out Seed Cohorts & Simulator Parity Contract

1. **Exact Simulator Engine Pin**: All main confirmation cells run under `libsumo` **`SUMO 1.22.0`** (`CFCMT_EXPECTED_SUMO_VERSION=1.22.0`, with `CFCMT_REQUIRE_LIBSUMO_VERSION=1.22.0` honored identically as an alias; fail-closed on mismatch even when resuming cached checkpoints) across `jtl110gpu2` and `jtl311linux`, guaranteeing exact engine parity with the frozen Phase-3 `MPLight-CV (ep16)` archive (`experiments/tsc_partial_cv_pilot_20261118/phase3_rl_baselines_repaired_result.json`).
2. **Pre-Registered 20-Seed Main Confirmation Matrix (`n = 20` independent seeds per panel, fixed upfront — zero adaptive peeking)**:
   - **Panel 1 (`LA` + `Jinan` 3 demand regimes)**: `920101–920120` (`20` independent seeds).
   - **Panel 2 (`Salt Lake City` `400S` + `State St`)**: `930101–930120` (`20` independent seeds).
   - **Sub-cohort A — Legacy Benchmark Pairing (`920101–920110` / `930101–930110`, 10 seeds)**: Held out from all Route-A development (`0` cells run during DEV), enabling exact 60/60 cell-matched pairing with frozen `MPLight-CV (ep16)` (fail-closed if any of the 60 cells is missing).
   - **Sub-cohort B — Strictly Globally-Untouched Replication (`920111–920120` / `930111–930120`, 10 seeds)**: Never executed by any legacy or Route-A script in repository history; reported both pooled (`n = 20`) and separately (`n = 10` replication check).

---

## 3. Endpoints, Unit of Inference, & Multiplicity Families

- **Unit of Inference**: Independent traffic simulation seed `s`. Within each seed `s`, multi-scenario cities (`Jinan`: 3 regimes; `Salt Lake`: 2 arterials) are averaged to one city-level scalar `Y_{c,s}` BEFORE any cross-seed inference; scenarios/lanes/epochs are NEVER treated as independent replications.
- **Equal-Weight 3-City Estimand**:
  $$D_s = \underbrace{\frac{1}{3}\bigl[(Y_{\text{LA},s_1} - Y^{\text{base}}_{\text{LA},s_1}) + (Y_{\text{Jinan},s_1} - Y^{\text{base}}_{\text{Jinan},s_1})\bigr]}_{\text{Panel 1 } (s_1 \in \{920101..920120\})} + \underbrace{\frac{1}{3}(Y_{\text{SL},s_2} - Y^{\text{base}}_{\text{SL},s_2})}_{\text{Panel 2 } (s_2 \in \{930101..930120\})}$$
- **Primary Endpoint**: Equal-weight 3-city mean trip waiting time (s).
- **Key Secondary Endpoint**: Equal-weight 3-city system vehicle-hours (`veh-h`).
- **Safety Endpoints (reported separately)**: Completion ratio, collision incidents, starting teleports, zero-collapse count.
- **Inference Method**: Paired two-panel block sign-flip permutation test (`100,000` Monte Carlo flips for `20+20=40` seeds; exact `2^20` for `10+10` sub-cohorts) + `10,000`-draw paired seed-level block bootstrap 95% CIs (`rng_seed = 20261119`), with step-down Holm-Bonferroni correction within each pre-specified family:
  - **Family 1 (Primary 20-Seed Confirmatory, 8 comparisons)**: `cfcmt_lq_b0_mp` vs `{cons_gp, maxred_cons_gp, cons_mp, cons_sagp, dense_h2o_lq_b0_mp, deconf_dense_h2o_lq_b0_mp, target_only_lq_fs30m_mp, source_placebo_lq_b0_mp}` on the full 20-seed 3-city matrix (strictly excluding 10-seed `mplight_cv_ep16`).
  - **Family 2 (10-Seed Frozen RL Benchmark, 2 comparisons)**: `cfcmt_lq_b0_mp` vs `mplight_cv_ep16` and `cfcmt_lq_fs60m_sagp` vs `mplight_cv_ep16` on exact 60/60 legacy benchmark cells (`920101–920110` / `930101–930110`).
  - **Family 3 (City-Specific LA Precision on 20 Seeds, 6 explicit pairs)**:
    - Superiority (`< 0`, two-sided Holm-adjusted across Family 3): `cfcmt_lq_b0_mp` vs `cons_gp`, `cfcmt_lq_b0_mp` vs `cons_mp`, `cfcmt_lq_b0_mp` vs `deconf_dense_h2o_lq_b0_mp`, and `cfcmt_lq_b0_mp` vs `source_placebo_lq_b0_mp`.
    - Practical non-inferiority (`upper 95% CI <= +5.0 s`): `cfcmt_lq_b0_mp` vs `cons_sagp` and `cfcmt_lq_fs60m_sagp` vs `cons_sagp` (plus `cfcmt_lq_b0_mp` vs `cons_mp` / `source_placebo_lq_b0_mp`).
  - **Sub-Cohort Replication Audit**: Separately reports Sub-cohort A (`...101–...110`, 10-seed legacy benchmark pairing) and Sub-cohort B (`...111–...120`, 10-seed strictly globally-untouched replication check) with full city tables and Family 1 paired audits.

---

## 4. Secondary Validation Suites

1. **Experiment C — Three Independent Adaptation Draws (`d ∈ {0, 1, 2}`)**:
   - Draw 0: `(771201, 771202)`; Draw 1: `(771203, 771204)`; Draw 2: `(771205, 771206)`.
   - Evaluated on the 10-seed benchmark test panel (`Y_{s,d}`) as a **nested design** (never pooled as 30 independent seeds!). Reports across-draw mean, between-draw SD, worst-draw performance, collapse count (`0/3` vs `B=0`), and delta relative to zero-shot `B=0`.
2. **Experiment D — CV Penetration Curve (`p_cv ∈ {0.05, 0.10, 0.20, 0.50, 1.00}`)**:
   - **Nested CV Sampling**: Guaranteed by deterministic `blake2b(seed:cv:veh_id) < p_cv` (`5% ⊂ 10% ⊂ 20% ⊂ 50% ⊂ 100%`) under common random numbers (same traffic demand & seeds).
   - **Frozen Calibration Policy**: Re-fit `CFCMT-LQ` at each matched target penetration `p_cv` on source passive trajectories collected at that `p_cv` (deployed estimator matches fleet penetration); `Oracle-MP` is retained separately as the full-state reference ceiling even at `p_cv = 1.00`.

---

## 5. Scientific Claim Boundaries (No Overclaiming)

- **Mechanism Terminology**: Described as *causal-factored, physics-anchored latent-state transfer* (not claiming nonparametric causal identification of every learned residual head).
- **Analytical Control & Stability**: Proved as *Lipschitz action-margin preservation and practical Lyapunov drift bounded by estimation error $\epsilon_t$* — never claiming unconditional Max-Pressure stability independent of estimation error.
- **5% OOF Admission Gate**: Described as an *empirical-Bayes deployment safeguard* preventing marginal-noise departures from the zero-shot prior — not a distribution-free generalization guarantee.
- **Two-Seed Moving OOF Projection Proxy**: During few-shot adaptation (`adapt_few_shot`), `M1b` (`moving`) OOF cross-validation uses an outer capacity upper bound projected from the held-out `M1a` (`halted`) prediction before final joint capacity clipping at deployment. This keeps held-out halted labels isolated from moving OOF selection, and is transparently documented as a decoupled OOF proxy rather than a nested joint-OOF bound.
- **Non-Incoming Downstream Exit-Conversion Proxy**: When an outgoing link is a controlled incoming approach of a downstream signalized intersection, all controllers (`Oracle`, `Cons`, and learned) use its downstream effective demand `lane_q_eff[out_lane]`. For non-incoming outgoing links (network sinks and split-edge intermediate links in OpenStreetMap corridors): `Oracle` uses full-state `h + 0.35 * v + 0.025 * raw_occ`; `Cons` uses partial-CV `max(shockwave_q, cons_q) + 0.35 * est_moving + 0.025 * est_occ_pct`; and learned controllers convert their `M2` predicted downstream occupancy `lane_down_occ` via `0.35 * est_veh` (`est_veh = (occ_pct / 100) * (L / 5.0)`).
- **Server-Data-Only Hygiene**: All `.npz`/`.pkl`/checkpoint files remain strictly on remote server `data_*` directories; local repository stores only compact JSON/MD receipts (`< 2 MiB` for 20-seed confirmation).

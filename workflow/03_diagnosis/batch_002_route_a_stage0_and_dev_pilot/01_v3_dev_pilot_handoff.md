# Batch 002 Handoff — Route-A `CFCMT-LQ` v3 Stage-0 & 21-Policy DEV Pilot Pre-Confirmation Audit

- **Branch / Frozen Commit SHA**: `auto/route-a-latent-queue` @ `bd59833e9e0387a421a2fa4f843336e4fc5217db`
- **Unit Tests**: `23/23 passed in 5.59s` (`experiments/tsc_latent_queue_transfer_20261203/tests/`)
- **Virgin-Seed Isolation**: **100% STRICT** — ONLY `DEV_SEEDS = (7077, 8087)` and `ADAPT_SEEDS = (5057, 6067)` have been touched. **ZERO** virgin seeds (`920101–920110`, `930101–930110`) or independent adaptation draws (`771201–771206`) have been executed.
- **Server-Data-Only Hygiene**: All `.npz` (211 MB) and `.pkl` artifacts stay strictly on remote servers (`data_v3/`). Local repo holds only compact JSON/Markdown summaries (`96 KB` Stage-0 + `228 KB` DEV pilot).

---

## 1. Scientific Breakthroughs from v2 Failure Forensics $\to$ v3 Architecture

### 1.1 Discovery 1: Static-Geometry Domain Fingerprinting & Green-Phase Lock-In
In our initial v2 DEV pilot, **every** standard MSE queue estimator that included raw static geometry (`lane_length_m`, `speed_limit_mps`, `lane_cap`, `freeflow_tt`, `down_lane_length`) collapsed catastrophically on asymmetric target arterials (`la_1x4` wait `486s–776s`, switch count collapsing from `240` $\to$ `32–58` switches/hr!):
- **Root-Cause Proof (Single-Feature Swap Forensics)**:
  - Each of the 6 source domains has a nearly unique `(lane_length_m, speed_limit_mps)` signature (`Hangzhou = 700m / 11.1`, `Atlanta = 50–115m / 11.1`, `Ingolstadt = 47m / 13.9`, `Cologne = 98m / 14.3`, `RESCO = 236m / 14.9`).
  - `LA (len = 52.4m, spd = 11.1)` fell directly into oversaturated `Atlanta`'s fingerprint leaf, causing v2 `CFCMT-LQ B=0` to predict **`+3.04` halted vehicles (`q_eff = 4.88`) on completely drained GREEN lanes (`is_green=1, cv_halted=0, anchor_halted=0.08`)** — higher than competing `RED` side-streets waiting `90+s` (`q_eff = 4.83`)!
  - Swapping ONE single feature (`lane_length_m` from LA `47.3m` $\to$ Jinan `800m`) immediately dropped LA's spurious green residual from **`+3.039` $\to$ `-0.049` (`delta = -3.088`)**!
- **v3 Causal Solution (`lane_features.py`)**:
  - **Strictly exclude static city-fingerprinting geometry** (`lane_length_m`, `speed_limit_mps`, `lane_cap`, `freeflow_tt`, `down_lane_length`, plus `expected_ff_moving` in `M1a`) from the learned `CFCMT-LQ` causal mechanism heads (`M1a: halted`, `M1b: moving`, `M2: down_occ`).
  - Inject road geometry **strictly through analytical physics equations**: physical sandwich capacity bound (`lane_cap = L / 7.5`), Little's-law moving anchor (`expected_ff_moving = ema_60 * L / v_max`), and dimensionless ratios (`anchor_halted_cap_ratio`, `cv_max_halt_dist_ratio`, `down_cons_q_ratio`).
  - Retain all static geometry inside `DENSE_FEATURE_NAMES` for the capacity-matched non-causal **`Dense-H2O-LQ`** baseline.
  - **Result**: LA zero-shot offline `q_eff` RMSE dropped `4.365 -> 3.560` (-18.4%) and closed-loop LA wait dropped by **`-520 seconds`** (`776.7s -> 256.0s`, `0` collisions!), while capacity-matched `Dense-H2O-LQ` (same HGB hyperparameters, same anchors, same sandwich bounds) still collapsed to **`576–592s`** on LA!

### 1.2 Discovery 2: Control-Consistent Red-Gated Few-Shot Calibration + 5% Relative OOF Admission Gate (`cfcmt_lq_model.py`)
1. **Red-Gated Halted Adaptation**: Unconditional additive bias `b_halted > 0` in `EmpiricalBayesMechanismAdapter` injects a constant phantom green-phase floor on drained green lanes, reducing phase switches and hurting Oracle agreement (`76.7% -> 65.7%` on LA). In v3, `halted` `(a, b)` is fit strictly on red/CV-halted lanes (`(is_green < 0.5) | (cv_halted > 0)`), and positive `b > 0` is gated off drained green lanes (`is_green >= 0.5 & cv_halted == 0`).
2. **5% Relative OOF Empirical-Bayes Admission Threshold (`min_rel_oof_improvement = 0.05`)**: On non-stationary ramping corridors (`LA`), early 15–60 min passive windows yield only `1.2%–4.5%` noisy OOF MSE reductions that overfit early low-demand periods, whereas genuinely shifted unseen topologies (`Salt Lake City`) achieve `10.6%–18.4%` OOF MSE reductions across all 3 mechanisms. Requiring $\ge 5\%$ relative 2-fold seed-OOF MSE reduction before departing from the zero-shot causal prior $(a_m, b_m) = (1, 0)$ guarantees zero-shot prior safety on well-transferred cities while unlocking full monotonic few-shot gains on shifted cities.

### 1.3 Discovery 3: Universal Analytical Backpressure Law (`MP` & `SAGP`) + Moving-Weight Non-Incoming Exit Scaling
- In Stage-0 (`DEV_SEEDS = (7077, 8087)`), **`Oracle-MP` (`100.07s`)** and **`Oracle-SAGP` (`down_queue_weight = 0.75`, `100.37s`, `411.98 veh-h`)** both outperform `Oracle-GP` (`105.63s`, especially on `saltlake_400s_peak`: `22.2–23.7s` vs `45.2s`).
- For non-incoming outgoing connectors/exits (`out_lane not in lane_q_eff`), `_compute_partial_cv_down_q` converts predicted `down_occ` (%) to moving-demand scale `0.35 * est_veh` matching `Oracle-GP/MP`'s `0.35 * v` coefficient.
- Every ablation (`Dense-H2O-LQ`, `Target-Only-LQ`, `Source-Placebo-LQ`) is evaluated apples-to-apples under **BOTH** `MP` (zero-hyperparameter analytical law) and `SAGP` (`down_queue_weight = 0.75`).

---

## 2. Complete v3 DEV Pilot Results (`DEV_SEEDS = (7077, 8087)`, 252 Closed-Loop Cells, `p_cv = 0.10`, 16 Source Sim-Hours)

### 2.1 Closed-Loop 3-City Equal-Weight Summary (`results/v3_pilot_dev/version_report.md`)

| Policy | 3-City Wait (s) | 3-City Veh-Hours | Completion | LA Wait | Jinan Wait | SaltLake Wait | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_mp` (full-state ceiling) | 100.07 | 417.62 | 0.9232 | 190.21 | 92.30 | 17.69 | 0 |
| `oracle_sagp` (full-state ceiling) | 100.37 | 411.98 | 0.9274 | 192.62 | 92.03 | 16.47 | 2 |
| `cons_gp` (frozen baseline) | 149.94 | 488.01 | 0.8714 | 282.14 | 142.78 | 24.89 | 0 |
| `maxred_cons_gp` | 150.09 | 487.60 | 0.8712 | 285.45 | 139.95 | 24.89 | 0 |
| `cons_mp` | 140.80 | 470.36 | 0.8835 | 254.91 | 140.90 | 26.58 | 2 |
| `cons_sagp` | 138.20 | 470.72 | 0.8863 | 249.88 | 139.86 | 24.86 | 0 |
| **`cfcmt_lq_b0_mp` (Zero-Shot)** | **134.45** | **466.61** | **0.8862** | **256.01** | **125.21** | **22.14** | **0** |
| **`cfcmt_lq_fs30m_mp` (30m FS)** | **134.29** | **466.61** | **0.8857** | **256.01** | **125.70** | **21.15** | **0** |
| **`cfcmt_lq_b0_sagp` (Zero-Shot)** | **134.57** | **462.15** | **0.8865** | **257.64** | **123.03** | **23.03** | **0** |
| **`cfcmt_lq_fs60m_sagp` (60m FS)** | **133.75** | **460.86** | **0.8874** | **257.64** | **123.03** | **20.57** | **0** |
| `dense_h2o_lq_b0_mp` | 242.68 | 548.18 | 0.7672 | 576.18 | 130.84 | 21.02 | 0 |
| `dense_h2o_lq_b0_sagp` | 248.42 | 549.46 | 0.7661 | 592.22 | 129.05 | 23.99 | 1 |
| `target_only_lq_fs30m_mp` | 543.00 | 688.87 | 0.6661 | 1459.93 | 142.73 | 26.34 | 0 |
| `target_only_lq_fs30m_sagp` | 424.09 | 635.65 | 0.7050 | 1103.42 | 138.90 | 29.95 | 0 |
| `source_placebo_lq_b0_mp` | 142.05 | 486.50 | 0.8796 | 253.38 | 143.34 | 29.43 | 0 |
| `source_placebo_lq_b0_sagp` | 136.26 | 475.46 | 0.8881 | 239.12 | 143.70 | 25.96 | 2 |

### 2.2 Offline Holdout Mechanism RMSE (`q_eff` / `down_occ`)
- **Jinan**: `Cons-GP 4.827 / 3.119` $\to$ **`CFCMT-LQ B=0 4.077 / 2.320`** (beats `Dense-H2O 4.128 / 2.401`, `Target-Only 4.296`, `Placebo 5.103`).
- **LA**: `Cons-GP 4.631 / 6.942` $\to$ **`CFCMT-LQ B=0 3.560 / 4.381`** (beats `Cons-GP`, `Target-Only 3.568`, `Placebo 4.027`; near-tied with `Dense-H2O 3.527` offline while beating it by `-320s` closed-loop!).
- **Salt Lake**: `Cons-GP 5.336 / 8.764` $\to$ **`CFCMT-LQ B=0 2.777 / 5.507`** $\to$ **`FS15m 2.555`** $\to$ **`FS30m 2.536`** $\to$ **`FS60m 2.485 / 4.947`** (beats `Dense-H2O 2.932`, `Target-Only 3.013`, `Placebo 6.308`).

---

## 3. Proposed Frozen Virgin Confirmation Protocol (Seeking Pre-Confirmation Audit)

1. **Frozen Virgin 10-Seed Main Matrix (`SUMO 1.22.0` across `jtl110gpu2` + `jtl311linux`, exact parity with frozen `MPLight-CV ep16`)**:
   - Seeds: `920101–920110` (LA + 3 Jinan regimes), `930101–930110` (Salt Lake `400S` & `State St`), `p_cv = 0.10`, all 21 policies (`1,260` cells) + paired frozen `MPLight-CV (ep16)` from `phase3_rl_baselines_repaired_result.json`.
   - Pre-registered primary headline estimators: **`cfcmt_lq_b0_mp`** (zero-shot, zero control hyperparameters), **`cfcmt_lq_fs30m_mp`** (30-min few-shot), and **`cfcmt_lq_fs60m_sagp`** (spillback-aware best overall).
   - **Check**: On `LA` (`la_1x4`), DEV 2-seed showed `cfcmt_lq_b0_mp (256.0s)` vs `cons_mp (254.9s)` and `cons_sagp (249.9s)` — only `1–6s` apart on 2 seeds (while beating `cons_gp 282.1s` by `-26.1s` and beating `cons_mp`/`cons_sagp` on 3-city wait and veh-hours!). Should we run **20 virgin seeds** on `la_1x4` (or all 3 cities if 10-seed LA CI straddles 0) to guarantee statistical power on LA?
2. **3 Independent Adaptation Draws (`d=0: 771201/771202`, `d=1: 771203/771204`, `d=2: 771205/771206`)** verifying 0/3 collapses and low adaptation-draw variance.
3. **CV Penetration Curve (`p_cv ∈ {0.05, 0.10, 0.20, 0.50, 1.00}`)** comparing `Cons-GP`, `Cons-MP`, `Cons-SAGP`, `CFCMT-LQ B=0`, and `CFCMT-LQ FS30m` across all 3 cities.

## 4. Specific Audit Questions
1. **Code, Leakage & Statistical Rigor (Tier-1 Codex)**: Any P0/P1 bugs, leakage in Red-Gated OOF or 5% OOF admission gate, non-determinism, control-law mismatch, or result-dir hygiene defects in `bd59833e`?
2. **Methodological & Reviewer Stress-Test (Tier-2 ChatGPT `6 Pro` Max)**:
   - Does the **Static-Geometry Domain Fingerprinting + Green-Phase Lock-In + Control-Consistent Red-Gated Causal Transfer** narrative hold up to *IEEE T-ITS / TR-C* referee scrutiny?
   - Is `Dense-H2O-LQ` retaining static geometry a fair ablation (same capacity, more raw features) or will a referee demand an additional **"Deconfounded Dense-H2O-LQ"** (without static geometry, still unfactored across M1a/M1b/M2) to separately isolate (a) static-geometry deconfounding vs (b) 3-mechanism causal factoring?
   - Is `Source-Placebo-LQ` (`239.1s` on LA SAGP vs `257.6s` for `CFCMT-LQ B=0 SAGP` on 2 DEV seeds) a warning sign on LA, or just 2-seed LA noise (note `Source-Placebo` loses badly on Jinan `143.7s vs 123.0s` and SaltLake `26.0s vs 20.6s` and 3-city veh-hours `475.5 vs 460.9`)?
   - Should we lock `cfcmt_lq_b0_mp` + `cfcmt_lq_fs30m_mp` or `cfcmt_lq_b0_sagp` + `cfcmt_lq_fs60m_sagp` as our pre-registered primary arm before launching virgin confirmation?

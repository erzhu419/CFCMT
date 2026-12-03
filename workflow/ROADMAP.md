# CFCMT Route-A Research Roadmap (Code Hub North Star)

> **Target Venue**: *IEEE Transactions on Intelligent Transportation Systems* (T-ITS) / *Transportation Research Part C*
> **Active Branch**: `auto/route-a-latent-queue` (strictly isolated from frozen `experiments/tsc_partial_cv_pilot_20261118/` and `paper/CFCMT_TITS_PartialCV_20261119/`)
> **Active Experiment Package**: `experiments/tsc_latent_queue_transfer_20261203/`

---

## 1. First-Principles North Star (Returning to Original CFCMT Thesis)

Original CFCMT thesis ([md/Zero_Shot_and_Few_Shot_Cross_City_Causal_World_Model_Strategy.md](../md/Zero_Shot_and_Few_Shot_Cross_City_Causal_World_Model_Strategy.md)):
> **Do NOT directly transfer brittle black-box action policies across heterogeneous network topologies.** Instead, map all cities into an **invariant local physical coordinate system**, decompose domain shift into **causal physical mechanisms** (rather than a monolithic dense residual), and couple the transferred state/world model with a **provably stable analytical/MPC controller**.

### Why Prior TSC Lines Stalled (Verified Forensic Post-Mortem)
1. **Full-Observability TSC (`V1–V159`)**: Under 100% observability, Lyapunov-optimal `Exact GP / PhasePressure` leaves `< 1–2%` headroom across fresh seeds, smaller than cross-city domain-shift noise.
2. **Partial-CV Direct Action Ranking (`B1`, Nov 2026)**:
   - **60s Myopic Objective vs. 3600s Closed-Loop Stability**: Top-1 action agreement drops to `6/12` at `120 s` under deployed continuation; more target labels (`B=36`) degraded closed-loop waiting on LA (`435.5 s` vs `293.7 s`) and Salt Lake City (`65.92 s` vs `44.16 s`).
   - **Unanchored Small-Sample Tree Collapse**: Replacing `Cons-GP` with a 6-group HGB tree caused **2/3 independent LA adaptation draws to collapse (<50% completion on all 4 test seeds)**, adding `+137.25 veh-h` vs `Cons-GP` across 3 cities × 3 draws.
   - **Brittle Topology Routing (`K_min >= 6`)**: Forced Salt Lake City (8-phase 2-signal arterial) onto Hangzhou (4×4 grid), regressing waiting from `32.06 s` to `44.16 s` (10/10 seeds worse than `Cons-GP 26.13 s`).
   - **100× Compute Imbalance & Statistical Weakness**: Spent `1,321.74` sim-hours of prefix branching yet failed significance vs `Cons-GP` (`Holm p = 0.485`) and `MPLight-CV ep16` (`Holm p = 0.164`), and lost to 10-hour source-only RL in Jinan (`131.07 s` vs `151.03 s`).
   - **Contribution Inversion**: The strongest component (`Cons-GP`, `-325.8 s` over `Observed-MP`) was given away as a baseline instead of anchoring the transferable model.

---

## 2. Route-A Method Architecture: `CFCMT-LQ` (Causal-Factored Cross-City Latent Queue & Spillback Transfer)

### 2.1 Core Idea
Shift cross-city transfer from **topology-coupled 60s action ranking** to **topology-invariant, lane-level causal latent state estimation** under sparse CV telemetry (`p_cv = 10%`), plugged into a **universal Lyapunov-stable analytical pressure controller**.

Every controlled lane $\ell$ in every city — regardless of whether the intersection has 2, 4, or 8 phases — obeys the **same local traffic-flow sensing physics** (Poisson arrivals, shockwave queue propagation, discharge saturation, and downstream link storage).

### 2.2 Three Causal Physical Mechanisms (Distinct Parent Sets)
At decision epoch $t$ ($\Delta t = 10\text{ s}$), using **strictly causal `PartialCvObserver` telemetry** (ZERO unequipped-vehicle queries at deployment):
1. **Mechanism M1a — Latent Halted Queue Residual** $\Delta \hat{N}_{\mathrm{halted}}(\ell, t)$:
   - *Physical Anchor*: Conservation-shockwave anchor $\hat{q}_{\mathrm{phys}}(\ell, t) = \max(\hat{q}_{\mathrm{sw},\ell}(t), \hat{q}_{\mathrm{cons},\ell}(t))$.
   - *Causal Parents*: Lane geometry ($L_\ell, v_{\max,\ell}, L_\ell/L_{\mathrm{jam}}$), halted CV count & inverse-$p_{\mathrm{CV}}$ estimate, shockwave tail distance & memory, conservation queue, red/green elapsed age, 60s/300s CV arrival EMAs, CV halt wait sum/max, time since last CV, sibling-lane demand/halted cues on the same approach, and $p_{\mathrm{CV}}$.
2. **Mechanism M1b — Latent Moving/Approaching Demand Residual** $\Delta \hat{N}_{\mathrm{moving}}(\ell, t)$:
   - *Physical Anchor*: Inverse-penetration moving CV proxy $(n_\ell^{\mathrm{CV}} - h_\ell^{\mathrm{CV}})/p_{\mathrm{CV}}$ smoothed with arrival-rate free-flow occupancy $\hat{\lambda}_{\ell,60}\cdot(L_\ell/v_{\max,\ell})$.
   - *Causal Parents*: Moving/slow CV counts, CV mean speed ratio $\bar{v}_\ell^{\mathrm{CV}}/v_{\max,\ell}$, 60s/300s arrival EMAs, green elapsed age, upstream 1-hop intersection discharge/queue summary, lane free-flow travel time $L_\ell/v_{\max,\ell}$, and $p_{\mathrm{CV}}$.
3. **Mechanism M2 — Latent Downstream Spillback / Occupancy Residual** $\Delta \hat{O}_{\mathrm{down}}(\ell, t)$:
   - *Physical Anchor*: Downstream physical occupancy proxy $\min(100, \max(o_{\mathrm{down}}^{\mathrm{CV}}/p_{\mathrm{CV}}, 100 \cdot 5.0 \cdot \max(\hat{q}_{\mathrm{sw,down}}, \hat{q}_{\mathrm{cons,down}})/L_{\mathrm{down}}))$ (using 5.0 m vehicle length consistent with SUMO's occupancy definition).
   - *Causal Parents*: Downstream lane CV count, halted/slow CV counts, downstream speed ratio, downstream shockwave & conservation queues, downstream red/green ages, downstream capacity $L_{\mathrm{down}}/L_{\mathrm{jam}}$, downstream intersection total demand, and $p_{\mathrm{CV}}$.

> **Shared Clearance Safety Contract (Consistent with Frozen T-ITS Benchmark)**: All adaptive controllers (both analytical baselines and learned estimators) score candidate phases strictly from `PartialCvObserver` (`p_cv`) telemetry with zero unequipped-vehicle leakage, while sharing the identical `SafePhaseExecutor` safety layer which checks internal junction lane occupancy solely for all-red clearance extension (never phase scoring).

### 2.3 Physical Sandwich Projection (Zero-Collapse Safety Invariant)
Every predicted physical state is projected onto deterministic, observed-CV-consistent joint physical bounds (reserving observed moving lower bound $\underline{n}_{\mathrm{mov}}^\mathrm{CV} = n_\ell^{\mathrm{CV}} - h_\ell^{\mathrm{CV}}$ before clipping halted demand so $\hat{N}_{\mathrm{halted}} + \hat{N}_{\mathrm{moving}} \le L_\ell/L_{\mathrm{jam}}$ whenever observed counts are feasible):
$$\hat{N}_{\mathrm{halted}}(\ell,t) = \operatorname{clip}\!\Big(\hat{q}_{\mathrm{phys}}(\ell,t) + \Delta\hat{N}_{\mathrm{halted}},\; \underline{q}_\ell^{\mathrm{CV}}(t),\; \max\!\big(\underline{q}_\ell^{\mathrm{CV}}(t),\; \frac{L_\ell}{L_{\mathrm{jam}}} - \underline{n}_{\mathrm{mov}}^\mathrm{CV}(t)\big)\Big)$$
$$\hat{N}_{\mathrm{moving}}(\ell,t) = \operatorname{clip}\!\Big(\hat{n}_{\mathrm{mov,phys}}(\ell,t) + \Delta\hat{N}_{\mathrm{moving}},\; \underline{n}_{\mathrm{mov}}^\mathrm{CV}(t),\; \max\!\big(\underline{n}_{\mathrm{mov}}^\mathrm{CV}(t),\; \frac{L_\ell}{L_{\mathrm{jam}}} - \hat{N}_{\mathrm{halted}}(\ell,t)\big)\Big)$$
$$\hat{O}_{\mathrm{down}}(\ell,t) = \operatorname{clip}\!\Big(\hat{o}_{\mathrm{phys,down}}(\ell,t) + \Delta\hat{O}_{\mathrm{down}},\; o_{\mathrm{down}}^{\mathrm{CV}},\; 100.0\Big)$$
Reconstructed effective lane demand aligns with SUMO's `Oracle-GP` occupancy fraction (`getLastStepOccupancy` $\in [0, 1]$):
$$\hat{q}_{\mathrm{eff}}(\ell,t) = 1.35\,\hat{N}_{\mathrm{halted}}(\ell,t) + 0.35\,\hat{N}_{\mathrm{moving}}(\ell,t) + 0.025\,\hat{o}_{\mathrm{frac}}(\ell,t)$$
where $\hat{o}_{\mathrm{frac}}(\ell,t) = \min\!\big(1.0,\; 5.0\cdot(\hat{N}_{\mathrm{halted}}+\hat{N}_{\mathrm{moving}})/L_\ell\big)$ (approximating measured SUMO occupancy fraction when vehicles have nominal length $5.0\text{ m}$).

### 2.4 Universal Analytical Control Laws (Strict Fair Ablation)
No per-target-city tuning! Every analytical law is tested identically across ALL cities and paired with BOTH pure physics (`Cons-*`) and transferred latent states (`CFCMT-LQ-*`):
1. **Exact Original GP (`+GP`)**: $S_{\mathrm{GP}}(a) = \sum_{\ell\in\mathcal{G}(a)} \hat{q}_{\mathrm{eff}}(\ell) - 0.02\,\bar{\hat{o}}_{\mathrm{down}}(a)$.
2. **Spillback-Aware GP (`+SAGP`)**: Informed strictly by Stage-0 **dev-seed-only** Oracle ceiling diagnosis (explaining why `Oracle-GP` lost to `Cons-GP` on Salt Lake `400S`: downstream spillback impedance and/or switching hysteresis). Frozen universal physics constants across all cities; ALWAYS compared against `Cons-SAGP` and `Oracle-SAGP`!

### 2.5 Zero-Branch Passive Data Collection & Empirical-Bayes Few-Shot Adaptation
- **Source Data (`~16` sim-hours total vs `1,321.74` sim-hours in B1)**: Standard 1-hour rollouts on the 6 source domains (`hangzhou_4x4_repaired`, `hangzhou_4x4_hetero_repaired`, `atlanta_1x5`, `cologne1`, `cologne3`, `ingolstadt7`, `grid4x4`, `arterial4x4`) on `SOURCE_SEEDS = (2027, 3037)` using mixed behavior policies (80% `Cons-GP` / 20% `Shockwave-GP`) -> `> 100,000` lane-epoch state rows, `state_restores = 0`, zero prefix branching!
- **Zero-Shot (`B=0`, target-label-free)**: Directly deploy multi-source mechanism estimators across LA, Jinan, and Salt Lake City (no brittle `K_min < 6` routing).
- **Few-Shot Passive Adaptation (`T_adapt in {15min, 30min, 60min}` on `ADAPT_SEEDS = (5057, 6067)`)**: Low-dimensional Empirical-Bayes Mechanism Calibration (per-mechanism ridge-shrunk affine + context-bias adapter shrunk toward identity $(1, 0)$ with OOF-selected shrinkage), preventing small-sample overfitting and guaranteeing monotonic stability across independent adaptation draws!

---

## 3. Strict Experimental Hygiene, Server-Only Storage & Non-Leakage Contracts

0. **Remote-Server-Only Data & Minimal Pullback Contract (MANDATORY)**:
   - ALL simulation datasets, lane-epoch trajectories, model pickles (`.pkl`/`.npz`/`.parquet`), and heavy raw artifacts MUST remain strictly on the **remote cluster server** under `/home/erzhu419/scheduleurm_work/CFCMT_route_a_latent_queue_20261203/`.
   - Local WSL and git ONLY pull back & store **minimal analyzable result summaries and compact version-performance records** (`< 500 KB` JSON/MD summaries: per-city/per-seed aggregate metrics, offline RMSE tables, paired statistical tests, and SHA256/config receipts) via a dedicated compact `--result-dir` (strictly separated from heavy `--data-dir` / `--ckpt-dir` on the remote server). NEVER sync or commit multi-MB raw trajectory datasets or `.pkl` files to local WSL!

1. **Zero Target-Test Leakage**:
   - Held-out virgin test seeds: `920101–920110` (LA, Jinan) and `930101–930110` (Salt Lake City) — NEVER inspected during development or hyperparameter selection.
   - Development seeds ONLY: `7077, 8087` (and source seeds `2027, 3037` / adapt seeds `5057, 6067`).
   - Final confirmation expansion: independent adaptation draws (`771201–771206`) + expanded virgin test seeds (e.g., 20–30 seeds for high statistical power on LA).
2. **Strict Deployment Non-Leakage**:
   - `extract_lane_features()` NEVER receives `sumo_api` and reads ONLY `PartialCvObserver` observations + static lane geometry + 1-hop observer summaries.
   - Automated AST + runtime unit test enforces this invariant.
3. **Architecture-Matched & Physics-Matched Controls**:
   - `Oracle-GP`, `Oracle-SAGP` (100% full-state ceilings)
   - `Cons-GP`, `MaxRed-Cons-GP`, `Cons-SAGP` (pure physics estimators)
   - `Dense-H2O-LQ` (unfactored full-feature 3-head residual estimator with matched capacity, anchors, bounds, and static geometry) & `Deconfounded-Dense-H2O-LQ` (same unfactored 3-head dense estimator with static geometry excluded, isolating head-specific causal parent factoring vs static-geometry deconfounding)
   - `Target-Only-LQ` (same passive target budget, 0 source data)
   - `Source-Placebo-LQ` (permuted source labels)
   - Frozen `MPLight-CV (ep16)`, `Trans-MPLight-CV (source-only / ep2)`, and old `CFCMT (B=0/6/36)` from `experiments/tsc_partial_cv_pilot_20261118/`.

---

## 4. Quantitative Success Gates (Code Stage Complete Criteria)

1. **Offline State Estimation Gate**: `CFCMT-LQ (Zero-Shot)` reduces lane `q_eff` RMSE & downstream occupancy RMSE vs `Cons-GP` physical estimator on **3/3 target cities**, and outperforms `Dense-H2O-LQ` & `Deconfounded-Dense-H2O-LQ` in closed-loop 3-city control (while Few-Shot activates via the 5% relative OOF admission safeguard on shifted cities without destabilizing zero-shot prior behavior).
2. **Closed-Loop 3-City Dominance Gate (`p_cv = 10%`, Pre-Registered 20-Seed Confirmation + 10-Seed Frozen RL Benchmark)**:
   - Primary headline `cfcmt_lq_b0_mp` (and secondary `cfcmt_lq_b0_sagp` / `cfcmt_lq_fs30m_mp` / `cfcmt_lq_fs60m_sagp`) achieves **Holm-adjusted $p < 0.05$** improvement in 3-city equal-weight waiting time AND system vehicle-hours vs `Cons-GP`, `MaxRed-Cons-GP`, `Dense-H2O-LQ`, `Target-Only-LQ`, `Source-Placebo-LQ`, and frozen `MPLight-CV (ep16)`, while matching or beating law-matched `Cons-MP` / `Cons-SAGP` and isolating factoring vs `Deconfounded-Dense-H2O-LQ`.
   - **Positive closed-loop improvement vs `Cons-GP` in ALL 3 cities individually** (LA, Jinan, Salt Lake City) with non-inferiority (`<= +5.0 s`) on LA vs law-matched analytical MP/SAGP.
3. **Zero-Collapse Robustness Gate**: **0/3 adaptation-draw collapses** (<50% completion) across LA, Jinan, and Salt Lake City on independent adaptation draws.
4. **Penetration Curve Gate (`5% -> 100%`)**: Smooth improvement across `5%–20%` and graceful convergence to Oracle at `50%–100%` with zero degradation.
5. **Compute Efficiency Gate**: Source training collection `< 25` simulated hours (`> 50×` reduction vs B1's `1,321.74` hours).
6. **Dual-Model Convergence Gate**: Verified clean `commit_sha`, `pytest` 100% green, SHA256-verified ledgers, `Codex read-only` (`P0=0, P1=0`), and `ChatGPT Web 6 Pro` sign-off (`aligned`, `goal_achieved=True`).

---

## 5. Frozen Confirmation Outcome & Honest Claim Calibration (`ROADMAP_UPDATE` @ Round 3)

All pre-registered confirmation experiments completed on frozen code `45d02f64` (`SUMO 1.22.0`, `5,400` distinct newly evaluated non-frozen cells + `120` frozen Phase-3 RL cells = `5,520` distinct cells across `6,000` committed receipt rows). Per strict non-peeking discipline, virgin seeds are **never** re-tuned; instead, we record the exact status of Section 4's original pre-confirmation targets and calibrate final paper claims transparently:

- **Gate 1 (Offline State Estimation & Factoring Isolation)**: **MET FOR ZERO-SHOT (`B=0`)** (few-shot stability caveat recorded under Gate 3). Zero-shot `CFCMT-LQ` reduces `q_eff` and `down_occ` RMSE vs `Cons-GP` on 3/3 cities, and the near-factorial 3-step ladder on 20 virgin seeds isolates static-geometry deconfounding (`Dense-MP 260.76 s, 19/20 LA collapses` $\to$ `Deconf-Dense-MP 197.91 s, 4/20 LA collapses`) and causal head-specific parent factoring (`Deconf-Dense-MP 197.91 s` $\to$ `CFCMT-LQ B=0 MP 159.48 s, 1/20 LA collapse`).
- **Gate 2 (20-Seed Closed-Loop Dominance & LA Non-Inferiority)**: **PARTIALLY MET / CALIBRATED FOR HEAVY-TAILED BISTABLE LA REGIME**.
  - `cfcmt_lq_b0_mp` (`159.48 s`, `490.62 veh-h`, `0.8679` comp) ranks #1 among all zero-shot non-Oracle controllers overall and achieves the lowest non-Oracle LA collapse rate (`1/20 = 5%`, tied with `oracle_sagp`, vs `10%–100%` for all other baselines).
  - Pre-registered arithmetic-mean block sign-flip cleared Holm `p < 0.05` on **2/8** Family-1 pairs (`Dense-MP`, `Target-Only-MP`), **0/2** Family-2 pairs (`ep16`), **0/6** Family-3 LA superiority pairs, and **0/4** LA `+5.0 s` non-inferiority checks (`upper 95% CI = +63.12` to `+120.26 s`) because LA's discontinuous `4×` gridlock jumps (`486.59–2,219.07 s`) inflate arithmetic-mean permutation variance on `n=20`.
  - Supporting evidence (reported alongside, never replacing, the pre-registered primary tests): Sub-Cohort B strictly globally-untouched replication (`6/8` Holm `p < 0.05`: `cons_gp`, `maxred`, `cons_mp`, `dense`, `deconf_dense`, `target_only`), exploratory per-city 20-seed Holm (`8/8` Jinan `p = 1.53e-5`; `6/8` Salt Lake `p = 1.53e-5` to `0.0268`), and exploratory 20-seed 3-city Holm-adjusted Wilcoxon (`5/8` significant: `cons_gp 0.0219`, `maxred 0.0219`, `dense 0.0041`, `deconf_dense 0.0377`, `target_only 0.00084`).
- **Gate 3 (3-Draw Adaptation Robustness)**: **NOT MET ON STRICT CELL-LEVEL LA ZERO-COLLAPSE / CALIBRATED AS HONEST ZERO-SHOT SUPERIORITY FINDING**. Strict cell-level `< 0.50` collapse count was `1/10, 1/10, 2/10` (`4/30` LA cells for `cfcmt_lq_fs30m_mp` vs `16/30–20/30` for `Target-Only`, zero Jinan/Salt Lake collapses), and zero-shot `B=0` outperformed 3-draw few-shot EB overall by `11.73 s` (MP) / `9.65 s` (SAGP), while EB cut between-draw SD by `3.20×` (`18.86 s` vs `60.29 s`, `10.22×` variance reduction) vs matched 30-min Target-Only MP. Paper claims position **true zero-shot transfer (`B=0`)** as the primary contribution and Red-Gated EB as an optional bounded calibration mechanism.
- **Gate 4 (5%–100% Nested CV Penetration Curve)**: **MET FOR PRIMARY ARM `cfcmt_lq_b0_mp`** (secondary SAGP/few-shot arms exhibit intermediate LA fluctuations at `0.05–0.20`). Primary `cfcmt_lq_b0_mp` decreases monotonically at every penetration step in all 3 cities (`208.44 -> 179.26 -> 155.70 -> 116.21 -> 103.95 s`), beats `cons_mp` at 5/5 levels (`-82.25` to `-18.00 s`), and narrows its Oracle-MP (`101.63 s`) gap from `+14.58 s` at 50% to `+2.32 s` at 100% (`+0.35–2.32 s` across all CFCMT-LQ arms).
- **Gate 5 (Compute Efficiency `< 25` Source Sim-Hours)**: **MET FOR PRIMARY 10% FIT** (`16` passive source sim-hours, `state_restores = 0`, `82.6×` below B1's `1,321.74` sim-hours).
- **Gate 6 (Dual-Model Convergence)**: **CLOSED (`code_stage_complete`)** — frozen code `45d02f64`, `25/25` pytest green, `P0 = 0` confirmed twice by Tier-1 Codex read-only (`02_codex_audit.md`, `04_codex_reconcile.md`), Tier-2 ChatGPT Web `6 Pro` Max sign-off (`03_web_diagnosis.md`: `VERDICT: code_stage_complete`, `P0=0, P1=0, GOAL_ACHIEVED=true`), and final PI convergence decision (`05_final_convergence_decision.md`). Ready for immediate handoff to `paper-writing-relay`.

# Locked Terminology & Symbol Sheet (`CFCMT-LQ` IEEE TVT Manuscript)

## 1. Canonical Method & Baseline Names (Consistent Across Text, Tables, Figures)

| Internal Receipt Key | Canonical Paper Name | Category |
| :--- | :--- | :--- |
| `cfcmt_lq_b0_mp` | **CFCMT-LQ (Zero-Shot, MP)** (Primary) | Proposed (Zero-Shot, $B=0$) |
| `cfcmt_lq_fs30m_mp` | CFCMT-LQ (FS-30m, MP) | Proposed (Optional Few-Shot EB) |
| `cfcmt_lq_fs60m_mp` | CFCMT-LQ (FS-60m, MP) | Proposed (Optional Few-Shot EB) |
| `cfcmt_lq_b0_gp` | CFCMT-LQ (Zero-Shot, GP) | Proposed (Control-Law Variant) |
| `cfcmt_lq_b0_sagp` | CFCMT-LQ (Zero-Shot, SAGP) | Proposed (Control-Law Variant) |
| `cfcmt_lq_fs30m_sagp` | CFCMT-LQ (FS-30m, SAGP) | Proposed (Optional Few-Shot EB) |
| `cfcmt_lq_fs60m_sagp` | CFCMT-LQ (FS-60m, SAGP) | Proposed (Optional Few-Shot EB) |
| `oracle_mp` | Oracle-MP (Full Obs.) | Reference Ceiling (100% Obs.) |
| `oracle_gp` | Oracle-GP (Full Obs.) | Reference Ceiling (100% Obs.) |
| `oracle_sagp` | Oracle-SAGP (Full Obs.) | Reference Ceiling (100% Obs.) |
| `cons_mp` | Cons-MP | Analytical Partial-CV Physics |
| `cons_gp` | Cons-GP | Analytical Partial-CV Physics |
| `maxred_cons_gp` | MaxRed-Cons-GP | Analytical Partial-CV Physics |
| `cons_sagp` | Cons-SAGP | Analytical Partial-CV Physics |
| `mplight_cv_ep16` | MPLight-CV (16 ep.) | Sensor-Matched DRL (10-Seed Cohort) |
| `transfer_mplight_cv_ep2` | Trans-MPLight-CV (2 ep.) | Sensor-Matched Transfer DRL (10-Seed Cohort) |
| `dense_h2o_lq_b0_mp` | Dense-LQ (MP) | Ablation: Unfactored + Static Geometry (53 feat.) |
| `dense_h2o_lq_b0_sagp` | Dense-LQ (SAGP) | Ablation: Unfactored + Static Geometry (53 feat.) |
| `deconf_dense_h2o_lq_b0_mp` | Deconf-Dense-LQ (MP) | Ablation: Unfactored, Geometry Excluded (48 feat.) |
| `deconf_dense_h2o_lq_b0_sagp` | Deconf-Dense-LQ (SAGP) | Ablation: Unfactored, Geometry Excluded (48 feat.) |
| `source_placebo_lq_b0_mp` | Source-Placebo (MP) | Ablation: Domain-Permuted Source Residuals |
| `source_placebo_lq_b0_sagp` | Source-Placebo (SAGP) | Ablation: Domain-Permuted Source Residuals |
| `target_only_lq_fs30m_mp` | Target-Only (FS-30m, MP) | Ablation: Zero Source Data, 30-Min Target Fit |
| `target_only_lq_fs30m_sagp` | Target-Only (FS-30m, SAGP) | Ablation: Zero Source Data, 30-Min Target Fit |

## 2. Canonical Evaluation Cohort Names (Zero Internal Jargon)

- **Main 20-Seed Confirmation Panel**: 20 held-out test seeds per city (600 held-out 1-h runs per policy in LA/Jinan/Salt Lake = 120 runs/policy: 20 LA + 60 Jinan + 40 Salt Lake; wait: check exact count! 20 seeds × 6 scenarios = **120** 1-h runs per policy! Across 23 newly evaluated policies = **2,760** runs + 2 frozen DRL baselines on 10 seeds × 6 scenarios = **120** runs -> **2,880** main-panel runs!).
- **Cohort A (10-Seed Legacy Benchmark Cohort)**: Seeds 1–10 per city (matching the exact 60 cells of the frozen DRL benchmark).
- **Cohort B (10-Seed Unseen Replication Cohort)**: Seeds 11–20 per city (strictly disjoint from all prior development and benchmark cohorts).
- **Multi-Draw Adaptation Robustness Study (Experiment C)**: 3 independent 2-seed passive adaptation draws evaluated on the 10-seed Cohort A (720 runs).
- **Penetration-Rate Sensitivity Study (Experiment D)**: 5 nested CV penetration levels $p_{\mathrm{CV}} \in \{5\%, 10\%, 20\%, 50\%, 100\%\}$ on Cohort A (2,400 total rows; 1,920 non-overlapping runs beyond the shared 480 rows at 10% CV).
- **Total Evaluation Accounting**: 6,000 logged closed-loop records corresponding to **5,520 distinct simulation runs** (5,400 newly executed runs + 120 frozen DRL runs), all verified under identical SUMO 1.22.0 with zero automatic vehicle teleports.

## 3. Locked Mathematical Notation

| Symbol | Exact Meaning | Units / Domain |
| :--- | :--- | :--- |
| $\mathcal{I}$, $i \in \mathcal{I}$ | Set of signalized intersections | — |
| $\mathcal{L}_{\mathrm{in}}(i)$, $\mathcal{L}_{\mathrm{out}}(i)$ | Controlled incoming / immediate outgoing lanes of intersection $i$ | — |
| $\mathcal{A}_i$, $a \in \mathcal{A}_i$, $K_i$ | Feasible green phase set at intersection $i$ and cardinality | — |
| $\mathcal{G}_i(a)$, $\mathcal{O}_i(\ell, a)$ | Served green incoming lanes under phase $a$, and active exits of $\ell$ | — |
| $p_{\mathrm{CV}} \in (0, 1]$ | Connected-vehicle market penetration rate | dimensionless |
| $\Delta t_s = 1$~s, $\Delta t = 10$~s | Telemetry sampling interval / signal control epoch interval | s |
| $L_\ell$, $v_{\max,\ell}$, $C_\ell = L_\ell / L_{\mathrm{jam}}$ | Lane length ($\ge 5$~m), speed limit, nominal jam storage capacity | m, m/s, veh |
| $L_{\mathrm{jam}} = 7.5$~m, $L_{\mathrm{veh}} = 5.0$~m | Nominal jam spacing and effective vehicle length | m |
| $s_{\mathrm{sat}} = 0.45$~veh/s | Nominal per-lane saturation discharge rate | veh/s |
| $n_\ell^{\mathrm{CV}}, h_\ell^{\mathrm{CV}}, m_\ell^{\mathrm{CV}}, o_\ell^{\mathrm{CV}}$ | Observed total, halted, moving CV counts; CV spatial occupancy (%) | veh, % |
| $d_{\max,\ell}^{\mathrm{CV}}, d_\ell^{\mathrm{mem}}$ | Farthest halted CV distance to stop line and shockwave memory | m |
| $\hat{\lambda}_{\ell,\tau_w}(t)$ | Penetration-compensated arrival-rate EMA ($\tau_w \in \{60, 300\}$~s) | veh/s |
| $\hat{q}_{\mathrm{sw},\ell}, \hat{q}_{\mathrm{cons},\ell}$ | Shockwave and arrival--service conservation queue estimators | veh |
| $\mathcal{M}_{1a}, \mathcal{M}_{1b}, \mathcal{M}_2$ | Three causal physical mechanisms (halted, moving, downstream occ.) | — |
| $\mathbf{z}_{\ell}^{(h)} \in \R^{28}, \mathbf{z}_{\ell}^{(m)} \in \R^{16}, \mathbf{z}_{\ell}^{(o)} \in \R^{15}$ | Deconfounded mechanism-specific causal parent vectors | — |
| $a_\ell^{(h)}, a_\ell^{(m)}, a_\ell^{(o)}$ | Deterministic physical anchors for halted, moving, downstream occ. | veh, veh, % |
| $\delta_\ell^{(h)}, \delta_\ell^{(m)}, \delta_\ell^{(o)}$ | Learned mechanism residuals (source or EB-calibrated) | veh, veh, % |
| $\underline{h}_\ell, \underline{m}_\ell, \underline{o}_{\mathrm{down},\ell}$ | Observed-CV physical lower bounds | veh, veh, % |
| $\hat{h}_\ell, \hat{m}_\ell, \hat{o}_{\mathrm{down},\ell}$ | Jointly projected (sandwiched) physical state estimates | veh, veh, % |
| $h_\ell^\star, m_\ell^\star, o_{\mathrm{down},\ell}^\star$ | Ground-truth physical lane states (offline training / oracle only) | veh, veh, % |
| $\hat{q}_{\mathrm{eff},\ell}$ | Reconstructed effective lane demand ($1.35\hat{h}_\ell + 0.35\hat{m}_\ell + 0.025\hat{o}_{\mathrm{frac},\ell}$) | veh-eq |
| $P_i(a; q)$ | Analytical Max-Pressure phase score | veh-eq |
| $(\alpha_k, \beta_k, \lambda_k)$ | Optional Empirical-Bayes affine adapter parameters for mechanism $k$ | — |
| $\mathcal{R}_{\mathrm{act}}(\ell,t)$ | Active-red gating indicator ($\tau_{\mathrm{green},\ell} = 0$ or $h_\ell^{\mathrm{CV}} > 0$) | $\{0,1\}$ |
| $V(x) = \tfrac{1}{2}\sum_\ell x_\ell^2$ | Quadratic Lyapunov function in Theorem 3 | $\text{veh}^2$ |
| $\varepsilon_i(t), \gamma_i(t), \epsilon_t, \bar{\epsilon}$ | Phase pressure error, action margin, queue error, mean error bound | — |

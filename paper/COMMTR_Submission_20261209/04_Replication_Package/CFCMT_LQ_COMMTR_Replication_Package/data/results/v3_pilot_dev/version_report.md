# Route-A CFCMT-LQ Evaluation Report (dev)

- **confirmation_mode**: `none`
- **eval_split**: `dev`
- **p_cv**: `0.1`
- **adapt_draw_index**: `-1`
- **expanded_virgin_count**: `0`
- **sumo_version**: `1.22.0`
- **sagp_law**: `spillback_gp`
- **cells**: `276`

## 3-City Equal-Weight Closed-Loop Summary

| Policy | 3-City Wait (s) | 3-City Veh-Hours | Completion | LA Wait | Jinan Wait | SaltLake Wait | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_gp` | 105.63 | 424.15 | 0.9175 | 197.97 | 90.90 | 28.01 | 0 |
| `oracle_mp` | 100.07 | 417.62 | 0.9232 | 190.21 | 92.30 | 17.69 | 0 |
| `oracle_sagp` | 100.37 | 411.98 | 0.9274 | 192.62 | 92.03 | 16.47 | 2 |
| `cons_gp` | 149.94 | 488.01 | 0.8714 | 282.14 | 142.78 | 24.89 | 0 |
| `maxred_cons_gp` | 150.09 | 487.60 | 0.8712 | 285.45 | 139.95 | 24.89 | 0 |
| `cons_mp` | 140.80 | 470.36 | 0.8835 | 254.91 | 140.90 | 26.58 | 2 |
| `cons_sagp` | 138.20 | 470.72 | 0.8863 | 249.88 | 139.86 | 24.86 | 0 |
| `cfcmt_lq_b0_gp` | 138.21 | 473.19 | 0.8840 | 257.96 | 122.89 | 33.78 | 0 |
| `cfcmt_lq_b0_mp` | 134.45 | 466.61 | 0.8862 | 256.01 | 125.21 | 22.14 | 0 |
| `cfcmt_lq_b0_sagp` | 134.57 | 462.15 | 0.8865 | 257.64 | 123.03 | 23.03 | 0 |
| `cfcmt_lq_fs30m_gp` | 139.31 | 475.32 | 0.8813 | 257.96 | 122.48 | 37.49 | 0 |
| `cfcmt_lq_fs30m_mp` | 134.29 | 466.61 | 0.8857 | 256.01 | 125.70 | 21.15 | 0 |
| `cfcmt_lq_fs30m_sagp` | 135.23 | 462.94 | 0.8866 | 257.64 | 124.10 | 23.96 | 0 |
| `cfcmt_lq_fs60m_mp` | 134.40 | 466.62 | 0.8855 | 256.01 | 125.21 | 21.99 | 0 |
| `cfcmt_lq_fs60m_sagp` | 133.75 | 460.86 | 0.8874 | 257.64 | 123.03 | 20.57 | 0 |
| `dense_h2o_lq_b0_mp` | 242.68 | 548.18 | 0.7672 | 576.18 | 130.84 | 21.02 | 0 |
| `dense_h2o_lq_b0_sagp` | 248.42 | 549.46 | 0.7661 | 592.22 | 129.05 | 23.99 | 1 |
| `deconf_dense_h2o_lq_b0_mp` | 141.93 | 481.20 | 0.8815 | 276.17 | 128.10 | 21.53 | 0 |
| `deconf_dense_h2o_lq_b0_sagp` | 148.48 | 478.31 | 0.8729 | 295.10 | 127.08 | 23.25 | 0 |
| `target_only_lq_fs30m_mp` | 543.00 | 688.87 | 0.6661 | 1459.93 | 142.73 | 26.34 | 0 |
| `target_only_lq_fs30m_sagp` | 424.09 | 635.65 | 0.7050 | 1103.42 | 138.90 | 29.95 | 0 |
| `source_placebo_lq_b0_mp` | 142.05 | 486.50 | 0.8796 | 253.38 | 143.34 | 29.43 | 0 |
| `source_placebo_lq_b0_sagp` | 136.26 | 475.46 | 0.8881 | 239.12 | 143.70 | 25.96 | 2 |

## Pre-Registered Family 1: Primary 3-City Confirmatory (`cfcmt_lq_b0_mp`)

| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `b0_mp_vs_cons_gp` | `cfcmt_lq_b0_mp` vs `cons_gp` | `la:2,jinan:2,saltlake:2` | -15.48 [-19.83, -11.14] | 1 | -21.40 [-27.44, -15.36] | 1 |
| `b0_mp_vs_maxred_cons_gp` | `cfcmt_lq_b0_mp` vs `maxred_cons_gp` | `la:2,jinan:2,saltlake:2` | -15.64 [-21.74, -9.54] | 1 | -20.98 [-28.73, -13.24] | 1 |
| `b0_mp_vs_cons_mp` | `cfcmt_lq_b0_mp` vs `cons_mp` | `la:2,jinan:2,saltlake:2` | -6.35 [-17.39, +4.70] | 1 | -3.75 [-19.34, +11.83] | 1 |
| `b0_mp_vs_cons_sagp` | `cfcmt_lq_b0_mp` vs `cons_sagp` | `la:2,jinan:2,saltlake:2` | -3.75 [-9.92, +2.42] | 1 | -4.11 [-8.37, +0.15] | 1 |
| `b0_mp_vs_dense_mp` | `cfcmt_lq_b0_mp` vs `dense_h2o_lq_b0_mp` | `la:2,jinan:2,saltlake:2` | -108.23 [-115.03, -101.42] | 1 | -81.56 [-82.32, -80.81] | 1 |
| `b0_mp_vs_deconf_dense_mp` | `cfcmt_lq_b0_mp` vs `deconf_dense_h2o_lq_b0_mp` | `la:2,jinan:2,saltlake:2` | -7.48 [-11.90, -3.06] | 1 | -14.59 [-17.81, -11.38] | 1 |
| `b0_mp_vs_target_only_mp` | `cfcmt_lq_b0_mp` vs `target_only_lq_fs30m_mp` | `la:2,jinan:2,saltlake:2` | -408.55 [-408.88, -408.22] | 1 | -222.26 [-223.76, -220.76] | 1 |
| `b0_mp_vs_source_placebo_mp` | `cfcmt_lq_b0_mp` vs `source_placebo_lq_b0_mp` | `la:2,jinan:2,saltlake:2` | -7.60 [-11.67, -3.54] | 1 | -19.89 [-24.37, -15.40] | 1 |

## Pre-Registered Family 3: City-Specific LA Superiority & Non-Inferiority (`margin = +5.0 s`)

| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `la_b0_mp_vs_cons_gp` | `cfcmt_lq_b0_mp` vs `cons_gp` | `la:2` | -26.13 [-35.39, -16.87] (NI:PASS) | 1 | -36.12 [-48.30, -23.95] | 1 |
| `la_b0_mp_vs_cons_mp` | `cfcmt_lq_b0_mp` vs `cons_mp` | `la:2` | +1.10 [-28.71, +30.90] (NI:FAIL) | 1 | +15.06 [-25.46, +55.59] | 1 |
| `la_b0_mp_vs_deconf_dense_mp` | `cfcmt_lq_b0_mp` vs `deconf_dense_h2o_lq_b0_mp` | `la:2` | -20.16 [-30.57, -9.75] (NI:PASS) | 1 | -40.29 [-44.74, -35.84] | 1 |
| `la_b0_mp_vs_source_placebo_mp` | `cfcmt_lq_b0_mp` vs `source_placebo_lq_b0_mp` | `la:2` | +2.63 [-9.17, +14.42] (NI:FAIL) | 1 | -25.26 [-37.21, -13.31] | 1 |
| `la_b0_mp_vs_cons_sagp` | `cfcmt_lq_b0_mp` vs `cons_sagp` | `la:2` | +6.12 [-11.96, +24.21] (NI:FAIL) | 1 | +10.63 [-1.08, +22.35] | 1 |
| `la_fs60m_sagp_vs_cons_sagp` | `cfcmt_lq_fs60m_sagp` vs `cons_sagp` | `la:2` | +7.75 [-6.62, +22.13] (NI:FAIL) | 1 | -2.25 [-5.54, +1.05] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -11.73 [-12.88, -10.58] | 1 | -14.82 [-18.81, -10.83] | 1 |
| `maxred_cons_gp` | -11.89 [-14.79, -8.98] | 1 | -14.40 [-16.68, -12.12] | 1 |
| `cons_mp` | -2.59 [-10.44, +5.26] | 1 | +2.83 [-3.91, +9.57] | 1 |
| `cons_sagp` | +0.00 [-2.97, +2.98] | 1 | +2.47 [-2.24, +7.18] | 1 |
| `dense_h2o_lq_b0_sagp` | -110.21 [-115.26, -105.15] | 1 | -76.27 [-82.38, -70.16] | 1 |
| `deconf_dense_h2o_lq_b0_sagp` | -10.27 [-14.32, -6.22] | 1 | -5.11 [-14.09, +3.87] | 1 |
| `target_only_lq_fs30m_sagp` | -285.88 [-417.16, -154.60] | 1 | -162.45 [-217.06, -107.85] | 1 |
| `source_placebo_lq_b0_sagp` | +1.95 [-0.95, +4.85] | 1 | -2.26 [-13.51, +8.99] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -15.48 [-19.83, -11.14] | 1 | -21.40 [-27.44, -15.36] | 1 |
| `maxred_cons_gp` | -15.64 [-21.74, -9.54] | 1 | -20.98 [-28.73, -13.24] | 1 |
| `cons_mp` | -6.35 [-17.39, +4.70] | 1 | -3.75 [-19.34, +11.83] | 1 |
| `cons_sagp` | -3.75 [-9.92, +2.42] | 1 | -4.11 [-8.37, +0.15] | 1 |
| `dense_h2o_lq_b0_mp` | -108.23 [-115.03, -101.42] | 1 | -81.56 [-82.32, -80.81] | 1 |
| `deconf_dense_h2o_lq_b0_mp` | -7.48 [-11.90, -3.06] | 1 | -14.59 [-17.81, -11.38] | 1 |
| `target_only_lq_fs30m_mp` | -408.55 [-408.88, -408.22] | 1 | -222.26 [-223.76, -220.76] | 1 |
| `source_placebo_lq_b0_mp` | -7.60 [-11.67, -3.54] | 1 | -19.89 [-24.37, -15.40] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -15.37 [-18.73, -12.01] | 1 | -25.86 [-28.12, -23.61] | 1 |
| `maxred_cons_gp` | -15.53 [-20.64, -10.41] | 1 | -25.45 [-28.46, -22.43] | 1 |
| `cons_mp` | -6.23 [-16.29, +3.83] | 1 | -8.21 [-19.07, +2.64] | 1 |
| `cons_sagp` | -3.64 [-8.82, +1.55] | 1 | -8.58 [-11.55, -5.60] | 1 |
| `dense_h2o_lq_b0_sagp` | -113.85 [-117.84, -109.86] | 1 | -87.31 [-91.68, -82.95] | 1 |
| `deconf_dense_h2o_lq_b0_sagp` | -13.91 [-16.89, -10.92] | 1 | -16.16 [-23.40, -8.92] | 1 |
| `target_only_lq_fs30m_sagp` | -289.52 [-423.02, -156.03] | 1 | -173.50 [-232.22, -114.78] | 1 |
| `source_placebo_lq_b0_sagp` | -1.69 [-3.53, +0.14] | 1 | -13.31 [-22.82, -3.80] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -10.62 [-12.27, -8.98] | 1 | -12.69 [-18.37, -7.00] | 1 |
| `maxred_cons_gp` | -10.78 [-14.18, -7.39] | 1 | -12.27 [-16.24, -8.30] | 1 |
| `cons_mp` | -1.49 [-9.83, +6.86] | 1 | +4.96 [-3.11, +13.03] | 1 |
| `cons_sagp` | +1.11 [-2.36, +4.57] | 1 | +4.60 [-1.81, +11.01] | 1 |
| `dense_h2o_lq_b0_sagp` | -109.11 [-114.92, -103.29] | 1 | -74.14 [-81.94, -66.34] | 1 |
| `deconf_dense_h2o_lq_b0_sagp` | -9.17 [-13.98, -4.35] | 1 | -2.98 [-13.66, +7.69] | 1 |
| `target_only_lq_fs30m_sagp` | -284.78 [-416.56, -153.00] | 1 | -160.32 [-216.26, -104.38] | 1 |
| `source_placebo_lq_b0_sagp` | +3.05 [-0.62, +6.72] | 1 | -0.13 [-13.07, +12.81] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -15.65 [-19.17, -12.13] | 1 | -21.40 [-26.03, -16.77] | 1 |
| `maxred_cons_gp` | -15.81 [-21.09, -10.53] | 1 | -20.98 [-27.32, -14.64] | 1 |
| `cons_mp` | -6.51 [-16.74, +3.71] | 1 | -3.75 [-17.93, +10.43] | 1 |
| `cons_sagp` | -3.92 [-9.27, +1.43] | 1 | -4.11 [-6.96, -1.26] | 1 |
| `dense_h2o_lq_b0_mp` | -108.39 [-115.83, -100.95] | 1 | -81.56 [-83.39, -79.74] | 1 |
| `deconf_dense_h2o_lq_b0_mp` | -7.65 [-11.24, -4.05] | 1 | -14.59 [-16.40, -12.78] | 1 |
| `target_only_lq_fs30m_mp` | -408.72 [-409.68, -407.75] | 1 | -222.26 [-222.70, -221.82] | 1 |
| `source_placebo_lq_b0_mp` | -7.77 [-11.01, -4.52] | 1 | -19.89 [-22.96, -16.81] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -14.70 [-17.00, -12.41] | 1 | -25.07 [-28.34, -21.81] | 1 |
| `maxred_cons_gp` | -14.86 [-18.91, -10.81] | 1 | -24.66 [-26.21, -23.11] | 1 |
| `cons_mp` | -5.57 [-14.56, +3.43] | 1 | -7.42 [-16.78, +1.93] | 1 |
| `cons_sagp` | -2.97 [-7.09, +1.15] | 1 | -7.79 [-11.77, -3.80] | 1 |
| `dense_h2o_lq_b0_sagp` | -113.18 [-118.17, -108.20] | 1 | -86.52 [-91.90, -81.14] | 1 |
| `deconf_dense_h2o_lq_b0_sagp` | -13.24 [-17.23, -9.26] | 1 | -15.37 [-23.62, -7.12] | 1 |
| `target_only_lq_fs30m_sagp` | -288.86 [-421.29, -156.43] | 1 | -172.71 [-229.93, -115.49] | 1 |
| `source_placebo_lq_b0_sagp` | -1.03 [-3.86, +1.81] | 1 | -12.52 [-23.04, -2.00] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs60m_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -15.53 [-19.77, -11.30] | 1 | -21.39 [-27.26, -15.53] | 1 |
| `maxred_cons_gp` | -15.69 [-21.68, -9.70] | 1 | -20.98 [-28.56, -13.40] | 1 |
| `cons_mp` | -6.40 [-17.34, +4.54] | 1 | -3.75 [-19.16, +11.67] | 1 |
| `cons_sagp` | -3.80 [-9.86, +2.26] | 1 | -4.11 [-8.20, -0.02] | 1 |
| `dense_h2o_lq_b0_mp` | -108.28 [-114.98, -101.58] | 1 | -81.56 [-82.14, -80.97] | 1 |
| `deconf_dense_h2o_lq_b0_mp` | -7.53 [-11.86, -3.20] | 1 | -14.59 [-17.63, -11.54] | 1 |
| `target_only_lq_fs30m_mp` | -408.60 [-408.82, -408.38] | 1 | -222.25 [-223.58, -220.93] | 1 |
| `source_placebo_lq_b0_mp` | -7.65 [-11.61, -3.69] | 1 | -19.88 [-24.20, -15.57] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs60m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -16.19 [-19.33, -13.05] | 1 | -27.15 [-28.91, -25.39] | 1 |
| `maxred_cons_gp` | -16.35 [-21.24, -11.46] | 1 | -26.73 [-29.26, -24.21] | 1 |
| `cons_mp` | -7.05 [-16.89, +2.79] | 1 | -9.50 [-19.86, +0.86] | 1 |
| `cons_sagp` | -4.46 [-9.42, +0.51] | 1 | -9.86 [-12.35, -7.38] | 1 |
| `dense_h2o_lq_b0_sagp` | -114.67 [-118.43, -110.90] | 1 | -88.60 [-92.48, -84.72] | 1 |
| `deconf_dense_h2o_lq_b0_sagp` | -14.73 [-17.49, -11.97] | 1 | -17.45 [-24.20, -10.69] | 1 |
| `target_only_lq_fs30m_sagp` | -290.34 [-423.61, -157.07] | 1 | -174.79 [-233.01, -116.56] | 1 |
| `source_placebo_lq_b0_sagp` | -2.51 [-4.13, -0.90] | 1 | -14.60 [-23.62, -5.57] | 1 |

## Offline Mechanism RMSE Summary (`q_eff` / `down_occ`)

| Family | Model | `q_eff` RMSE | `down_occ` RMSE | `halted` RMSE |
| :--- | :--- | ---: | ---: | ---: |
| `jinan` | `cfcmt_lq_b0` | 4.077 | 2.320 | 2.913 |
| `jinan` | `cfcmt_lq_fs15m` | 4.142 | 2.733 | 2.955 |
| `jinan` | `cfcmt_lq_fs30m` | 4.077 | 2.555 | 2.913 |
| `jinan` | `cfcmt_lq_fs60m` | 4.077 | 2.320 | 2.913 |
| `jinan` | `cons_gp_estimator` | 4.827 | 3.119 | 3.640 |
| `jinan` | `deconf_dense_h2o_lq_b0` | 4.108 | 2.305 | 2.935 |
| `jinan` | `dense_h2o_lq_b0` | 4.128 | 2.401 | 2.950 |
| `jinan` | `physics_anchor` | 5.213 | 2.763 | 3.640 |
| `jinan` | `source_placebo_lq_b0` | 5.103 | 2.753 | 3.581 |
| `jinan` | `target_only_lq_fs30m` | 4.296 | 2.312 | 3.119 |
| `la` | `cfcmt_lq_b0` | 3.560 | 4.381 | 2.637 |
| `la` | `cfcmt_lq_fs15m` | 3.560 | 4.381 | 2.637 |
| `la` | `cfcmt_lq_fs30m` | 3.560 | 4.381 | 2.637 |
| `la` | `cfcmt_lq_fs60m` | 3.560 | 4.381 | 2.637 |
| `la` | `cons_gp_estimator` | 4.631 | 6.942 | 3.615 |
| `la` | `deconf_dense_h2o_lq_b0` | 3.582 | 4.731 | 2.653 |
| `la` | `dense_h2o_lq_b0` | 3.527 | 4.359 | 2.615 |
| `la` | `physics_anchor` | 4.114 | 9.279 | 3.027 |
| `la` | `source_placebo_lq_b0` | 4.027 | 9.221 | 2.984 |
| `la` | `target_only_lq_fs30m` | 3.568 | 4.226 | 2.650 |
| `saltlake` | `cfcmt_lq_b0` | 2.777 | 5.507 | 1.926 |
| `saltlake` | `cfcmt_lq_fs15m` | 2.555 | 5.166 | 1.798 |
| `saltlake` | `cfcmt_lq_fs30m` | 2.536 | 5.019 | 1.794 |
| `saltlake` | `cfcmt_lq_fs60m` | 2.485 | 4.947 | 1.767 |
| `saltlake` | `cons_gp_estimator` | 5.336 | 8.764 | 5.029 |
| `saltlake` | `deconf_dense_h2o_lq_b0` | 2.680 | 4.649 | 1.841 |
| `saltlake` | `dense_h2o_lq_b0` | 2.932 | 4.239 | 2.055 |
| `saltlake` | `physics_anchor` | 6.898 | 8.599 | 5.023 |
| `saltlake` | `source_placebo_lq_b0` | 6.308 | 8.588 | 4.592 |
| `saltlake` | `target_only_lq_fs30m` | 3.013 | 3.521 | 2.191 |

# Route-A CFCMT-LQ Evaluation Report (virgin)

- **confirmation_mode**: `main_20seed`
- **eval_split**: `virgin`
- **p_cv**: `0.1`
- **adapt_draw_index**: `-1`
- **expanded_virgin_count**: `20`
- **sumo_version**: `1.22.0`
- **sagp_law**: `spillback_gp`
- **cells**: `2880`

## 3-City Equal-Weight Closed-Loop Summary

| Policy | 3-City Wait (s) | 3-City Veh-Hours | Completion | LA Wait | Jinan Wait | SaltLake Wait | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_gp` | 106.63 | 424.66 | 0.9179 | 200.05 | 90.71 | 29.12 | 6 |
| `oracle_mp` | 102.78 | 424.04 | 0.9188 | 197.66 | 92.95 | 17.74 | 8 |
| `oracle_sagp` | 107.29 | 425.20 | 0.9146 | 213.62 | 92.03 | 16.22 | 6 |
| `cons_gp` | 185.29 | 508.72 | 0.8517 | 387.27 | 141.82 | 26.79 | 0 |
| `maxred_cons_gp` | 180.36 | 505.07 | 0.8544 | 373.29 | 141.01 | 26.79 | 2 |
| `cons_mp` | 193.59 | 508.00 | 0.8506 | 413.78 | 139.08 | 27.91 | 2 |
| `cons_sagp` | 173.16 | 499.14 | 0.8564 | 353.70 | 139.65 | 26.12 | 4 |
| `cfcmt_lq_b0_gp` | 170.46 | 497.43 | 0.8580 | 351.23 | 123.94 | 36.20 | 5 |
| `cfcmt_lq_b0_mp` | 159.48 | 490.62 | 0.8679 | 329.36 | 124.84 | 24.23 | 3 |
| `cfcmt_lq_b0_sagp` | 173.08 | 496.15 | 0.8554 | 370.53 | 123.71 | 24.99 | 4 |
| `cfcmt_lq_fs30m_gp` | 171.26 | 498.79 | 0.8573 | 351.23 | 123.91 | 38.65 | 5 |
| `cfcmt_lq_fs30m_mp` | 160.02 | 491.44 | 0.8681 | 329.36 | 126.08 | 24.62 | 3 |
| `cfcmt_lq_fs30m_sagp` | 173.01 | 496.09 | 0.8555 | 370.53 | 124.26 | 24.23 | 4 |
| `cfcmt_lq_fs60m_mp` | 159.33 | 490.46 | 0.8681 | 329.36 | 124.84 | 23.78 | 3 |
| `cfcmt_lq_fs60m_sagp` | 173.04 | 496.15 | 0.8556 | 370.53 | 123.71 | 24.87 | 5 |
| `dense_h2o_lq_b0_mp` | 260.76 | 553.65 | 0.7607 | 628.39 | 129.09 | 24.81 | 1 |
| `dense_h2o_lq_b0_sagp` | 239.59 | 541.32 | 0.7704 | 566.23 | 127.47 | 25.05 | 5 |
| `deconf_dense_h2o_lq_b0_mp` | 197.91 | 516.67 | 0.8375 | 441.02 | 128.83 | 23.88 | 5 |
| `deconf_dense_h2o_lq_b0_sagp` | 177.44 | 506.24 | 0.8520 | 377.76 | 127.90 | 26.66 | 2 |
| `target_only_lq_fs30m_mp` | 395.16 | 626.16 | 0.7154 | 1018.75 | 140.52 | 26.20 | 0 |
| `target_only_lq_fs30m_sagp` | 401.42 | 628.75 | 0.7116 | 1036.08 | 139.56 | 28.61 | 0 |
| `source_placebo_lq_b0_mp` | 200.67 | 516.50 | 0.8416 | 430.66 | 141.66 | 29.71 | 4 |
| `source_placebo_lq_b0_sagp` | 200.04 | 518.89 | 0.8417 | 428.58 | 143.31 | 28.24 | 2 |
| `mplight_cv_ep16` | 203.41 | 531.85 | 0.8268 | 445.29 | 135.06 | 29.90 | 2 |
| `transfer_mplight_cv_ep2` | 248.01 | 560.63 | 0.7871 | 567.47 | 150.51 | 26.04 | 1 |

## Pre-Registered Family 1: Primary 3-City Confirmatory (`cfcmt_lq_b0_mp`)

| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `b0_mp_vs_cons_gp` | `cfcmt_lq_b0_mp` vs `cons_gp` | `la:20,jinan:20,saltlake:20` | -25.82 [-77.65, +21.30] | 1 | -18.10 [-39.81, +3.67] | 0.5703 |
| `b0_mp_vs_maxred_cons_gp` | `cfcmt_lq_b0_mp` vs `maxred_cons_gp` | `la:20,jinan:20,saltlake:20` | -20.89 [-68.59, +25.06] | 1 | -14.45 [-35.73, +7.84] | 0.5703 |
| `b0_mp_vs_cons_mp` | `cfcmt_lq_b0_mp` vs `cons_mp` | `la:20,jinan:20,saltlake:20` | -34.12 [-94.96, +23.48] | 1 | -17.38 [-43.05, +7.37] | 0.5703 |
| `b0_mp_vs_cons_sagp` | `cfcmt_lq_b0_mp` vs `cons_sagp` | `la:20,jinan:20,saltlake:20` | -13.68 [-59.45, +31.03] | 1 | -8.53 [-31.69, +15.15] | 0.5703 |
| `b0_mp_vs_dense_mp` | `cfcmt_lq_b0_mp` vs `dense_h2o_lq_b0_mp` | `la:20,jinan:20,saltlake:20` | -101.29 [-131.68, -61.45] | 0.00105 | -63.04 [-81.34, -41.14] | 0.00056 |
| `b0_mp_vs_deconf_dense_mp` | `cfcmt_lq_b0_mp` vs `deconf_dense_h2o_lq_b0_mp` | `la:20,jinan:20,saltlake:20` | -38.44 [-90.41, +14.47] | 1 | -26.06 [-51.89, +0.25] | 0.4054 |
| `b0_mp_vs_target_only_mp` | `cfcmt_lq_b0_mp` vs `target_only_lq_fs30m_mp` | `la:20,jinan:20,saltlake:20` | -235.68 [-316.00, -154.08] | 8e-05 | -135.54 [-167.65, -100.86] | 8e-05 |
| `b0_mp_vs_source_placebo_mp` | `cfcmt_lq_b0_mp` vs `source_placebo_lq_b0_mp` | `la:20,jinan:20,saltlake:20` | -41.20 [-101.28, +13.62] | 0.9605 | -25.88 [-53.84, +0.24] | 0.4054 |

## Pre-Registered Family 2: 10-Seed Frozen RL Benchmark (`mplight_cv_ep16`)

| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `b0_mp_vs_mplight_cv_ep16` | `cfcmt_lq_b0_mp` vs `mplight_cv_ep16` | `la:10,jinan:10,saltlake:10` | -24.16 [-74.29, +27.10] | 0.7737 | -25.91 [-51.97, -3.36] | 0.1327 |
| `fs60m_sagp_vs_mplight_cv_ep16` | `cfcmt_lq_fs60m_sagp` vs `mplight_cv_ep16` | `la:10,jinan:10,saltlake:10` | -5.95 [-46.67, +44.66] | 0.8057 | -18.68 [-41.66, +4.33] | 0.1583 |

## Pre-Registered Family 3: City-Specific LA Superiority & Non-Inferiority (`margin = +5.0 s`)

| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `la_b0_mp_vs_cons_gp` | `cfcmt_lq_b0_mp` vs `cons_gp` | `la:20` | -57.91 [-213.68, +83.82] | 1 | -28.48 [-93.62, +36.85] | 1 |
| `la_b0_mp_vs_cons_mp` | `cfcmt_lq_b0_mp` vs `cons_mp` | `la:20` | -84.42 [-267.30, +88.03] (NI:FAIL) | 1 | -29.01 [-106.52, +45.47] | 1 |
| `la_b0_mp_vs_deconf_dense_mp` | `cfcmt_lq_b0_mp` vs `deconf_dense_h2o_lq_b0_mp` | `la:20` | -111.66 [-267.56, +46.92] | 1 | -72.97 [-150.90, +6.36] | 0.5247 |
| `la_b0_mp_vs_source_placebo_mp` | `cfcmt_lq_b0_mp` vs `source_placebo_lq_b0_mp` | `la:20` | -101.30 [-281.89, +63.12] (NI:FAIL) | 1 | -48.24 [-132.49, +30.18] | 1 |
| `la_b0_mp_vs_cons_sagp` | `cfcmt_lq_b0_mp` vs `cons_sagp` | `la:20` | -24.35 [-161.52, +109.27] (NI:FAIL) | 1 | -4.54 [-74.86, +66.51] | 1 |
| `la_fs60m_sagp_vs_cons_sagp` | `cfcmt_lq_fs60m_sagp` vs `cons_sagp` | `la:20` | +16.83 [-83.22, +120.26] (NI:FAIL) | 1 | +11.91 [-41.88, +60.80] | 1 |

## Sub-Cohort A: 10-Seed Legacy Benchmark (`...101–...110`)

| Pair | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `b0_mp_vs_cons_gp` | `la:10,jinan:10,saltlake:10` | -40.80 [-141.79, +52.46] | 1 | -22.63 [-64.80, +18.78] | 1 |
| `b0_mp_vs_maxred_cons_gp` | `la:10,jinan:10,saltlake:10` | -32.67 [-126.76, +58.26] | 1 | -18.76 [-60.40, +23.46] | 1 |
| `b0_mp_vs_cons_mp` | `la:10,jinan:10,saltlake:10` | -61.46 [-176.80, +52.63] | 1 | -25.97 [-75.17, +22.76] | 1 |
| `b0_mp_vs_cons_sagp` | `la:10,jinan:10,saltlake:10` | +0.20 [-83.15, +86.96] | 1 | +1.81 [-35.47, +42.89] | 1 |
| `b0_mp_vs_dense_mp` | `la:10,jinan:10,saltlake:10` | -87.57 [-136.51, -15.67] | 0.2804 | -54.30 [-83.87, -16.66] | 0.1807 |
| `b0_mp_vs_deconf_dense_mp` | `la:10,jinan:10,saltlake:10` | -41.40 [-136.15, +56.32] | 1 | -24.88 [-70.01, +22.18] | 1 |
| `b0_mp_vs_target_only_mp` | `la:10,jinan:10,saltlake:10` | -193.10 [-321.61, -72.13] | 0.1252 | -113.51 [-160.85, -61.28] | 0.03139 |
| `b0_mp_vs_source_placebo_mp` | `la:10,jinan:10,saltlake:10` | -31.52 [-121.31, +53.67] | 1 | -19.06 [-57.24, +18.21] | 1 |

## Sub-Cohort B: 10-Seed Strictly Globally-Untouched Replication (`...111–...120`)

| Pair | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `b0_mp_vs_cons_gp` | `la:10,jinan:10,saltlake:10` | -10.83 [-16.22, -5.77] | 0.003271 | -13.58 [-24.11, -3.79] | 0.1265 |
| `b0_mp_vs_maxred_cons_gp` | `la:10,jinan:10,saltlake:10` | -9.10 [-13.07, -5.51] | 0.001568 | -10.14 [-19.54, -1.63] | 0.1996 |
| `b0_mp_vs_cons_mp` | `la:10,jinan:10,saltlake:10` | -6.77 [-11.03, -3.01] | 0.009689 | -8.80 [-16.87, -1.56] | 0.1996 |
| `b0_mp_vs_cons_sagp` | `la:10,jinan:10,saltlake:10` | -27.57 [-73.40, -2.18] | 0.05196 | -18.86 [-46.47, -1.10] | 0.1996 |
| `b0_mp_vs_dense_mp` | `la:10,jinan:10,saltlake:10` | -115.01 [-147.01, -87.15] | 0.001455 | -71.77 [-91.30, -53.17] | 0.0008545 |
| `b0_mp_vs_deconf_dense_mp` | `la:10,jinan:10,saltlake:10` | -35.48 [-84.53, -7.15] | 0.0203 | -27.23 [-52.58, -9.32] | 0.05008 |
| `b0_mp_vs_target_only_mp` | `la:10,jinan:10,saltlake:10` | -278.27 [-375.74, -186.23] | 0.0003357 | -157.58 [-197.05, -118.93] | 9.155e-05 |
| `b0_mp_vs_source_placebo_mp` | `la:10,jinan:10,saltlake:10` | -50.88 [-133.64, -0.09] | 0.1171 | -32.71 [-76.64, -1.12] | 0.1996 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -14.84 [-65.27, +36.27] | 1 | -11.29 [-33.44, +10.86] | 1 |
| `maxred_cons_gp` | -9.91 [-57.07, +41.10] | 1 | -7.64 [-29.56, +15.28] | 1 |
| `cons_mp` | -23.13 [-81.84, +34.20] | 1 | -10.57 [-36.98, +15.12] | 1 |
| `cons_sagp` | -2.70 [-42.17, +43.64] | 1 | -1.72 [-22.68, +22.32] | 1 |
| `dense_h2o_lq_b0_sagp` | -69.13 [-99.18, -25.06] | 0.03276 | -43.90 [-60.99, -21.21] | 0.01673 |
| `deconf_dense_h2o_lq_b0_sagp` | -6.98 [-47.15, +40.60] | 1 | -8.82 [-27.93, +13.83] | 1 |
| `target_only_lq_fs30m_sagp` | -230.96 [-311.79, -153.04] | 0.00016 | -131.32 [-162.44, -98.89] | 8e-05 |
| `source_placebo_lq_b0_sagp` | -29.59 [-71.39, -1.76] | 0.5498 | -21.47 [-42.56, -5.29] | 0.1844 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -25.82 [-77.65, +21.30] | 1 | -18.10 [-39.81, +3.67] | 0.5703 |
| `maxred_cons_gp` | -20.89 [-68.59, +25.06] | 1 | -14.45 [-35.73, +7.84] | 0.5703 |
| `cons_mp` | -34.12 [-94.96, +23.48] | 1 | -17.38 [-43.05, +7.37] | 0.5703 |
| `cons_sagp` | -13.68 [-59.45, +31.03] | 1 | -8.53 [-31.69, +15.15] | 0.5703 |
| `dense_h2o_lq_b0_mp` | -101.29 [-131.68, -61.45] | 0.00105 | -63.04 [-81.34, -41.14] | 0.00056 |
| `deconf_dense_h2o_lq_b0_mp` | -38.44 [-90.41, +14.47] | 1 | -26.06 [-51.89, +0.25] | 0.4054 |
| `target_only_lq_fs30m_mp` | -235.68 [-316.00, -154.08] | 8e-05 | -135.54 [-167.65, -100.86] | 8e-05 |
| `source_placebo_lq_b0_mp` | -41.20 [-101.28, +13.62] | 0.9605 | -25.88 [-53.84, +0.24] | 0.4054 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -12.22 [-60.30, +28.93] | 1 | -12.57 [-33.71, +6.00] | 0.8433 |
| `maxred_cons_gp` | -7.29 [-52.23, +32.49] | 1 | -8.91 [-29.50, +9.71] | 0.8724 |
| `cons_mp` | -20.52 [-65.81, +8.66] | 1 | -11.85 [-32.51, +2.68] | 0.8433 |
| `cons_sagp` | -0.08 [-33.31, +34.49] | 1 | -2.99 [-20.84, +13.46] | 0.8724 |
| `dense_h2o_lq_b0_sagp` | -66.51 [-97.88, -26.13] | 0.02156 | -45.17 [-63.99, -22.05] | 0.00679 |
| `deconf_dense_h2o_lq_b0_sagp` | -4.37 [-13.53, +8.16] | 1 | -10.09 [-18.58, -0.03] | 0.2797 |
| `target_only_lq_fs30m_sagp` | -228.34 [-312.19, -144.32] | 0.00048 | -132.59 [-165.84, -96.06] | 0.00016 |
| `source_placebo_lq_b0_sagp` | -26.97 [-81.22, +18.72] | 1 | -22.74 [-48.76, +0.37] | 0.4777 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -14.03 [-64.43, +37.10] | 1 | -9.93 [-32.11, +12.42] | 1 |
| `maxred_cons_gp` | -9.10 [-56.37, +42.21] | 1 | -6.28 [-28.22, +16.74] | 1 |
| `cons_mp` | -22.33 [-81.04, +34.91] | 1 | -9.21 [-35.54, +16.68] | 1 |
| `cons_sagp` | -1.90 [-41.53, +44.52] | 1 | -0.35 [-21.53, +23.62] | 1 |
| `dense_h2o_lq_b0_sagp` | -68.33 [-98.41, -24.36] | 0.0357 | -42.53 [-59.63, -19.77] | 0.02653 |
| `deconf_dense_h2o_lq_b0_sagp` | -6.18 [-46.20, +41.28] | 1 | -7.45 [-26.51, +15.08] | 1 |
| `target_only_lq_fs30m_sagp` | -230.16 [-311.21, -152.16] | 0.00016 | -129.95 [-161.18, -97.48] | 0.00016 |
| `source_placebo_lq_b0_sagp` | -28.78 [-70.62, -0.99] | 0.6787 | -20.10 [-41.14, -4.00] | 0.3101 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -25.27 [-76.94, +21.94] | 1 | -17.28 [-38.89, +4.47] | 0.6411 |
| `maxred_cons_gp` | -20.34 [-67.89, +25.49] | 1 | -13.62 [-34.73, +8.49] | 0.6411 |
| `cons_mp` | -33.57 [-94.34, +23.94] | 1 | -16.56 [-42.04, +8.08] | 0.6411 |
| `cons_sagp` | -13.14 [-58.91, +31.48] | 1 | -7.70 [-31.00, +15.94] | 0.6411 |
| `dense_h2o_lq_b0_mp` | -100.74 [-131.16, -60.88] | 0.00105 | -62.21 [-80.48, -40.32] | 0.00063 |
| `deconf_dense_h2o_lq_b0_mp` | -37.89 [-89.82, +14.91] | 1 | -25.23 [-50.93, +1.10] | 0.4523 |
| `target_only_lq_fs30m_mp` | -235.14 [-315.48, -153.46] | 8e-05 | -134.72 [-166.96, -100.10] | 8e-05 |
| `source_placebo_lq_b0_mp` | -40.65 [-100.79, +14.13] | 1 | -25.05 [-53.11, +1.21] | 0.4594 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -12.28 [-60.49, +28.74] | 1 | -12.63 [-33.55, +5.84] | 0.79 |
| `maxred_cons_gp` | -7.35 [-52.17, +32.30] | 1 | -8.98 [-29.35, +9.53] | 0.8543 |
| `cons_mp` | -20.58 [-65.82, +8.52] | 1 | -11.91 [-32.31, +2.41] | 0.79 |
| `cons_sagp` | -0.15 [-33.43, +34.40] | 1 | -3.06 [-20.95, +13.29] | 0.8543 |
| `dense_h2o_lq_b0_sagp` | -66.58 [-97.91, -26.38] | 0.02142 | -45.24 [-63.97, -22.32] | 0.00679 |
| `deconf_dense_h2o_lq_b0_sagp` | -4.43 [-13.66, +8.12] | 1 | -10.16 [-18.69, -0.18] | 0.2653 |
| `target_only_lq_fs30m_sagp` | -228.41 [-312.13, -144.57] | 0.00048 | -132.66 [-165.97, -96.21] | 0.00016 |
| `source_placebo_lq_b0_sagp` | -27.03 [-81.26, +18.77] | 1 | -22.81 [-48.92, +0.40] | 0.4712 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs60m_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -25.97 [-77.77, +21.13] | 1 | -18.26 [-39.87, +3.46] | 0.5547 |
| `maxred_cons_gp` | -21.04 [-68.59, +24.89] | 1 | -14.61 [-35.81, +7.63] | 0.5547 |
| `cons_mp` | -34.27 [-95.13, +23.48] | 1 | -17.54 [-43.13, +7.25] | 0.5547 |
| `cons_sagp` | -13.83 [-59.65, +30.74] | 1 | -8.69 [-31.92, +14.85] | 0.5547 |
| `dense_h2o_lq_b0_mp` | -101.44 [-131.82, -61.56] | 0.00105 | -63.19 [-81.42, -41.39] | 0.00049 |
| `deconf_dense_h2o_lq_b0_mp` | -38.59 [-90.54, +14.39] | 0.9843 | -26.21 [-52.07, +0.17] | 0.3964 |
| `target_only_lq_fs30m_mp` | -235.83 [-316.23, -154.24] | 8e-05 | -135.70 [-167.89, -101.12] | 8e-05 |
| `source_placebo_lq_b0_mp` | -41.35 [-101.40, +13.30] | 0.9504 | -26.04 [-54.01, +0.09] | 0.3964 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs60m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | -12.25 [-60.38, +28.92] | 1 | -12.57 [-33.76, +5.98] | 0.8398 |
| `maxred_cons_gp` | -7.32 [-52.30, +32.42] | 1 | -8.92 [-29.50, +9.67] | 0.8713 |
| `cons_mp` | -20.55 [-65.85, +8.58] | 1 | -11.86 [-32.46, +2.66] | 0.8398 |
| `cons_sagp` | -0.12 [-33.34, +34.47] | 1 | -3.00 [-20.83, +13.36] | 0.8713 |
| `dense_h2o_lq_b0_sagp` | -66.55 [-97.88, -26.19] | 0.02191 | -45.18 [-64.04, -22.17] | 0.00714 |
| `deconf_dense_h2o_lq_b0_sagp` | -4.40 [-13.60, +8.10] | 1 | -10.10 [-18.60, -0.07] | 0.2794 |
| `target_only_lq_fs30m_sagp` | -228.38 [-312.20, -144.39] | 0.00048 | -132.60 [-165.97, -96.03] | 0.00016 |
| `source_placebo_lq_b0_sagp` | -27.00 [-81.28, +18.73] | 1 | -22.75 [-48.76, +0.38] | 0.4781 |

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

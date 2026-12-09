# Route-A CFCMT-LQ Evaluation Report (dev)

- **eval_split**: `dev`
- **p_cv**: `0.1`
- **adapt_draw_index**: `-1`
- **sagp_law**: `spillback_gp`
- **cells**: `204`

## 3-City Equal-Weight Closed-Loop Summary

| Policy | 3-City Wait (s) | 3-City Veh-Hours | Completion | LA Wait | Jinan Wait | SaltLake Wait | Collisions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_mp` | 100.07 | 417.62 | 0.9232 | 190.21 | 92.30 | 17.69 | 0 |
| `oracle_gp` | 105.63 | 424.15 | 0.9175 | 197.97 | 90.90 | 28.01 | 0 |
| `oracle_sagp` | 100.26 | 409.18 | 0.9284 | 189.41 | 91.02 | 20.36 | 0 |
| `maxred_cons_gp` | 150.09 | 487.60 | 0.8712 | 285.45 | 139.95 | 24.89 | 0 |
| `cons_gp` | 149.94 | 488.01 | 0.8714 | 282.14 | 142.78 | 24.89 | 0 |
| `cons_mp` | 140.80 | 470.36 | 0.8835 | 254.91 | 140.90 | 26.58 | 2 |
| `cons_sagp` | 144.72 | 481.86 | 0.8787 | 268.30 | 143.47 | 22.38 | 0 |
| `cfcmt_lq_b0_gp` | 307.58 | 594.68 | 0.7315 | 764.95 | 123.33 | 34.46 | 0 |
| `cfcmt_lq_b0_sagp` | 307.57 | 584.65 | 0.7347 | 776.68 | 123.25 | 22.79 | 0 |
| `cfcmt_lq_b0_mp` | 342.86 | 610.98 | 0.7248 | 863.03 | 124.73 | 40.82 | 0 |
| `cfcmt_lq_fs30m_gp` | 254.89 | 555.57 | 0.7640 | 603.64 | 123.23 | 37.81 | 0 |
| `cfcmt_lq_fs30m_mp` | 184.56 | 510.69 | 0.8165 | 401.37 | 123.77 | 28.52 | 0 |
| `cfcmt_lq_fs30m_sagp` | 260.56 | 555.95 | 0.7647 | 622.87 | 122.18 | 36.61 | 0 |
| `cfcmt_lq_fs60m_sagp` | 194.91 | 519.39 | 0.8042 | 428.63 | 122.35 | 33.75 | 0 |
| `dense_h2o_lq_b0_sagp` | 212.59 | 525.24 | 0.7875 | 486.23 | 125.69 | 25.85 | 0 |
| `source_placebo_lq_b0_sagp` | 137.20 | 470.14 | 0.8892 | 238.13 | 146.15 | 27.32 | 0 |
| `target_only_lq_fs30m_sagp` | 267.78 | 567.41 | 0.7600 | 629.38 | 137.62 | 36.34 | 0 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +157.65 [+143.74, +171.55] | 0.875 | +106.67 [+103.86, +109.48] | 0.875 |
| `maxred_cons_gp` | +157.49 [+141.83, +173.15] | 0.875 | +107.08 [+102.56, +111.61] | 0.875 |
| `cons_mp` | +166.79 [+146.18, +187.39] | 0.875 | +124.32 [+111.96, +136.68] | 0.875 |
| `cons_sagp` | +162.87 [+145.24, +180.49] | 0.875 | +112.82 [+105.92, +119.71] | 0.875 |
| `dense_h2o_lq_b0_sagp` | +94.99 [+65.03, +124.95] | 0.875 | +69.45 [+64.11, +74.78] | 0.875 |
| `target_only_lq_fs30m_sagp` | +39.80 [+35.79, +43.81] | 0.875 | +27.27 [+19.61, +34.93] | 0.875 |
| `source_placebo_lq_b0_sagp` | +170.38 [+156.57, +184.19] | 0.875 | +124.55 [+120.85, +128.24] | 0.875 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +192.93 [+172.35, +213.51] | 0.875 | +122.97 [+107.98, +137.96] | 0.875 |
| `maxred_cons_gp` | +192.77 [+170.43, +215.10] | 0.875 | +123.39 [+106.68, +140.09] | 0.875 |
| `cons_mp` | +202.06 [+174.78, +229.34] | 0.875 | +140.62 [+116.08, +165.16] | 0.875 |
| `cons_sagp` | +198.14 [+173.84, +222.44] | 0.875 | +129.12 [+110.04, +148.20] | 0.875 |
| `dense_h2o_lq_b0_sagp` | +130.27 [+93.64, +166.90] | 0.875 | +85.75 [+68.23, +103.27] | 0.875 |
| `target_only_lq_fs30m_sagp` | +75.08 [+64.40, +85.76] | 0.875 | +43.58 [+35.25, +51.90] | 0.875 |
| `source_placebo_lq_b0_sagp` | +205.66 [+185.18, +226.15] | 0.875 | +140.85 [+127.58, +154.11] | 0.875 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_b0_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +157.64 [+136.56, +178.71] | 1 | +96.64 [+78.10, +115.18] | 1 |
| `maxred_cons_gp` | +157.48 [+138.16, +176.80] | 1 | +97.06 [+80.23, +113.88] | 1 |
| `cons_mp` | +166.77 [+152.08, +181.47] | 1 | +114.29 [+104.72, +123.85] | 1 |
| `cons_sagp` | +162.85 [+144.78, +180.93] | 1 | +102.79 [+87.50, +118.07] | 1 |
| `dense_h2o_lq_b0_sagp` | +94.98 [+91.84, +98.11] | 1 | +59.42 [+46.18, +72.65] | 1 |
| `target_only_lq_fs30m_sagp` | +39.79 [+9.32, +70.26] | 1 | +17.24 [-8.04, +42.53] | 1 |
| `source_placebo_lq_b0_sagp` | +170.37 [+148.58, +192.17] | 1 | +114.52 [+93.19, +135.84] | 1 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_gp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +104.96 [+46.79, +163.13] | 0.875 | +67.56 [+35.87, +99.25] | 0.875 |
| `maxred_cons_gp` | +104.80 [+44.87, +164.72] | 0.875 | +67.98 [+34.58, +101.38] | 0.875 |
| `cons_mp` | +114.09 [+49.22, +178.97] | 0.875 | +85.21 [+43.98, +126.44] | 0.875 |
| `cons_sagp` | +110.17 [+48.28, +172.07] | 0.875 | +73.71 [+37.93, +109.48] | 0.875 |
| `dense_h2o_lq_b0_sagp` | +42.30 [-33.34, +117.94] | 1 | +30.34 [-6.66, +67.33] | 1 |
| `target_only_lq_fs30m_sagp` | -12.89 [-61.16, +35.38] | 1 | -11.83 [-36.85, +13.18] | 1 |
| `source_placebo_lq_b0_sagp` | +117.69 [+59.62, +175.77] | 0.875 | +85.44 [+55.47, +115.40] | 0.875 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_mp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +34.62 [+18.53, +50.71] | 0.875 | +22.68 [+9.15, +36.21] | 0.875 |
| `maxred_cons_gp` | +34.46 [+16.62, +52.31] | 0.875 | +23.09 [+7.85, +38.33] | 0.875 |
| `cons_mp` | +43.76 [+20.96, +66.55] | 0.875 | +40.32 [+17.24, +63.40] | 0.875 |
| `cons_sagp` | +39.84 [+20.02, +59.65] | 0.875 | +28.82 [+11.20, +46.44] | 0.875 |
| `dense_h2o_lq_b0_sagp` | -28.04 [-61.90, +5.83] | 1 | -14.55 [-33.18, +4.08] | 0.875 |
| `target_only_lq_fs30m_sagp` | -83.23 [-89.53, -76.92] | 0.875 | -56.72 [-63.58, -49.86] | 0.875 |
| `source_placebo_lq_b0_sagp` | +47.36 [+31.36, +63.35] | 0.875 | +40.55 [+28.74, +52.36] | 0.875 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs30m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +110.62 [+35.12, +186.12] | 0.875 | +67.94 [+23.37, +112.52] | 0.875 |
| `maxred_cons_gp` | +110.46 [+33.21, +187.71] | 0.875 | +68.36 [+22.07, +114.65] | 0.875 |
| `cons_mp` | +119.76 [+37.56, +201.95] | 0.875 | +85.59 [+31.47, +139.72] | 0.875 |
| `cons_sagp` | +115.84 [+36.62, +195.05] | 0.875 | +74.09 [+25.43, +122.75] | 0.875 |
| `dense_h2o_lq_b0_sagp` | +47.96 [-43.59, +139.51] | 1 | +30.72 [-16.39, +77.82] | 1 |
| `target_only_lq_fs30m_sagp` | -7.23 [-72.83, +58.37] | 1 | -11.45 [-49.36, +26.46] | 1 |
| `source_placebo_lq_b0_sagp` | +123.36 [+47.96, +198.76] | 0.875 | +85.82 [+42.97, +128.67] | 0.875 |

## Paired 3-City Block Sign-Flip Audit: `cfcmt_lq_fs60m_sagp` (candidate minus baseline; negative = better)

| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |
| :--- | ---: | ---: | ---: | ---: |
| `cons_gp` | +44.97 [+40.03, +49.92] | 0.875 | +31.38 [+28.63, +34.13] | 0.875 |
| `maxred_cons_gp` | +44.81 [+38.11, +51.51] | 0.875 | +31.79 [+27.33, +36.25] | 0.875 |
| `cons_mp` | +54.11 [+42.46, +65.76] | 0.875 | +49.02 [+36.72, +61.32] | 0.875 |
| `cons_sagp` | +50.19 [+41.52, +58.86] | 0.875 | +37.52 [+30.68, +44.36] | 0.875 |
| `dense_h2o_lq_b0_sagp` | -17.68 [-39.03, +3.66] | 1 | -5.85 [-11.77, +0.07] | 0.875 |
| `target_only_lq_fs30m_sagp` | -72.88 [-79.09, -66.66] | 0.875 | -48.02 [-54.15, -41.89] | 0.875 |
| `source_placebo_lq_b0_sagp` | +57.71 [+52.86, +62.56] | 0.875 | +49.25 [+47.09, +51.42] | 0.875 |

## Offline Mechanism RMSE Summary (`q_eff` / `down_occ`)

| Family | Model | `q_eff` RMSE | `down_occ` RMSE | `halted` RMSE |
| :--- | :--- | ---: | ---: | ---: |
| `jinan` | `cfcmt_lq_b0` | 4.109 | 2.367 | 2.938 |
| `jinan` | `cfcmt_lq_fs15m` | 4.157 | 2.764 | 2.967 |
| `jinan` | `cfcmt_lq_fs30m` | 4.083 | 2.475 | 2.930 |
| `jinan` | `cfcmt_lq_fs60m` | 4.014 | 2.215 | 2.892 |
| `jinan` | `cons_gp_estimator` | 4.827 | 3.119 | 3.640 |
| `jinan` | `dense_h2o_lq_b0` | 4.122 | 2.387 | 2.945 |
| `jinan` | `physics_anchor` | 5.213 | 2.763 | 3.640 |
| `jinan` | `source_placebo_lq_b0` | 5.065 | 2.761 | 3.558 |
| `jinan` | `target_only_lq_fs30m` | 4.256 | 2.334 | 3.090 |
| `la` | `cfcmt_lq_b0` | 4.365 | 4.070 | 3.238 |
| `la` | `cfcmt_lq_fs15m` | 3.575 | 4.025 | 2.649 |
| `la` | `cfcmt_lq_fs30m` | 3.593 | 4.023 | 2.662 |
| `la` | `cfcmt_lq_fs60m` | 3.591 | 4.024 | 2.660 |
| `la` | `cons_gp_estimator` | 4.631 | 6.942 | 3.615 |
| `la` | `dense_h2o_lq_b0` | 3.528 | 4.306 | 2.616 |
| `la` | `physics_anchor` | 4.114 | 9.279 | 3.027 |
| `la` | `source_placebo_lq_b0` | 3.760 | 9.275 | 2.809 |
| `la` | `target_only_lq_fs30m` | 3.439 | 4.174 | 2.553 |
| `saltlake` | `cfcmt_lq_b0` | 2.667 | 5.465 | 1.898 |
| `saltlake` | `cfcmt_lq_fs15m` | 2.495 | 4.352 | 1.788 |
| `saltlake` | `cfcmt_lq_fs30m` | 2.483 | 4.314 | 1.785 |
| `saltlake` | `cfcmt_lq_fs60m` | 2.464 | 4.311 | 1.772 |
| `saltlake` | `cons_gp_estimator` | 5.336 | 8.764 | 5.029 |
| `saltlake` | `dense_h2o_lq_b0` | 2.927 | 4.298 | 2.053 |
| `saltlake` | `physics_anchor` | 6.898 | 8.599 | 5.023 |
| `saltlake` | `source_placebo_lq_b0` | 6.642 | 8.466 | 4.833 |
| `saltlake` | `target_only_lq_fs30m` | 3.013 | 3.521 | 2.191 |

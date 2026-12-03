# Stage-0 Dev-Only Diagnostic Report (`CFCMT-LQ`)

- **Seeds**: `[7077, 8087]` (`virgin_seeds_touched = False`)
- **CV Penetration**: `p_cv = 0.10`
- **Recommended Universal SAGP Key (Dev-Only)**: `sagp_strong`

## Part A: Pooled Lane-Level `Cons-GP` Estimation Error across 6 Target Scenarios

| Slice | Lane-Epochs | `halted` RMSE / Bias | `moving` RMSE / Bias | `q_eff` RMSE / Bias | `down_occ` RMSE / Bias |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `overall` | 375240 | 3.33 (+0.30) | 4.10 (+0.01) | 4.28 (-0.14) | 4.36 (-0.58) |
| `cv_veh == 0` | 296232 | 2.81 (-0.21) | 2.40 (-1.42) | 3.80 (-1.19) | 4.36 (-0.55) |
| `cv_veh >= 1` | 79008 | 4.79 (+2.22) | 7.63 (+5.41) | 5.72 (+3.82) | 4.36 (-0.72) |
| `true_down_occ >= 15%` | 2183 | 5.82 (+1.05) | 2.93 (-0.16) | 6.53 (+0.22) | 15.35 (-6.50) |
| `true_down_occ >= 40%` | 0 | 0.00 (+0.00) | 0.00 (+0.00) | 0.00 (+0.00) | 0.00 (+0.00) |
| `true_halted == 0` | 227484 | 1.70 (+0.61) | 4.38 (+0.13) | 2.46 (+0.71) | 4.31 (-0.51) |

## Part A2: Downstream Occupancy Quantiles (`true_down_occ`, %)

| Scenario | p50 | p90 | p95 | p99 | max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `jinan_3x4_real` | 2.55 | 6.36 | 7.71 | 10.84 | 18.12 |
| `jinan_3x4_real_2000` | 1.88 | 4.69 | 6.04 | 9.18 | 17.29 |
| `jinan_3x4_real_2500` | 2.29 | 5.62 | 6.88 | 9.66 | 16.66 |
| `la_1x4` | 1.31 | 9.47 | 14.12 | 20.27 | 24.21 |
| `saltlake_400s_peak` | 5.00 | 10.00 | 12.50 | 15.70 | 23.46 |
| `saltlake_state_peak` | 2.50 | 7.50 | 9.61 | 12.50 | 21.43 |

## Part B: Universal Analytical Control Ceiling Audit (3-City Equal-Weight Dev Means)

| Policy | 3-City Mean Waiting (s) | 3-City System Veh-Hours | Completion Ratio |
| :--- | ---: | ---: | ---: |
| `oracle_gp` | 105.63 | 424.15 | 0.9175 |
| `oracle_mp` | 100.07 | 417.62 | 0.9232 |
| `oracle_sagp_light` | 107.91 | 428.80 | 0.9179 |
| `oracle_sagp_strong` | 100.38 | 411.99 | 0.9274 |
| `oracle_gp_hyst` | 103.87 | 419.11 | 0.9233 |
| `cons_gp` | 149.94 | 488.01 | 0.8713 |
| `cons_mp` | 140.80 | 470.36 | 0.8835 |
| `cons_sagp_light` | 149.78 | 487.73 | 0.8714 |
| `cons_sagp_strong` | 138.20 | 470.73 | 0.8863 |
| `cons_gp_hyst` | 145.51 | 471.25 | 0.8707 |

## Per-Scenario Mean Waiting Time (s) on Dev Seeds

| Scenario | `oracle_gp` | `oracle_sagp_light` | `oracle_sagp_strong` | `oracle_gp_hyst` | `cons_gp` | `cons_sagp_light` | `cons_sagp_strong` | `cons_gp_hyst` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jinan_3x4_real` | 93.73 | 93.76 | 94.22 | 95.15 | 142.02 | 142.02 | 140.38 | 145.84 |
| `jinan_3x4_real_2000` | 90.81 | 89.56 | 91.98 | 89.67 | 143.94 | 143.94 | 144.55 | 145.47 |
| `jinan_3x4_real_2500` | 88.16 | 88.47 | 89.89 | 90.66 | 142.39 | 142.39 | 134.66 | 141.33 |
| `la_1x4` | 197.97 | 201.62 | 192.62 | 188.25 | 282.14 | 282.14 | 249.88 | 254.57 |
| `saltlake_400s_peak` | 45.18 | 52.21 | 22.20 | 52.28 | 36.87 | 35.84 | 33.91 | 63.85 |
| `saltlake_state_peak` | 10.85 | 10.80 | 10.75 | 10.79 | 12.90 | 12.97 | 15.82 | 11.61 |

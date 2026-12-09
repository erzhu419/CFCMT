# Stage-0 Dev-Only Diagnostic Report (`CFCMT-LQ`)

- **Seeds**: `[7077, 8087]` (`virgin_seeds_touched = False`)
- **CV Penetration**: `p_cv = 0.10`
- **Recommended Universal SAGP Key (Dev-Only)**: `sagp_strong`

## Part A: Pooled Lane-Level `Cons-GP` Estimation Error across 6 Target Scenarios

| Slice | Lane-Epochs | `halted` RMSE / Bias | `moving` RMSE / Bias | `q_eff` RMSE / Bias | `down_occ` RMSE / Bias |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `overall` | 375240 | 3.33 (+0.30) | 4.10 (+0.01) | 4.28 (-0.14) | 5.05 (+2.30) |
| `cv_veh == 0` | 296232 | 2.81 (-0.21) | 2.40 (-1.42) | 3.80 (-1.19) | 5.02 (+2.24) |
| `cv_veh >= 1` | 79008 | 4.79 (+2.22) | 7.63 (+5.41) | 5.72 (+3.82) | 5.17 (+2.52) |
| `true_down_occ >= 40%` | 0 | 0.00 (+0.00) | 0.00 (+0.00) | 0.00 (+0.00) | 0.00 (+0.00) |
| `true_halted == 0` | 227484 | 1.70 (+0.61) | 4.38 (+0.13) | 2.46 (+0.71) | 5.01 (+2.29) |

## Part B: Universal Analytical Control Ceiling Audit (3-City Equal-Weight Dev Means)

| Policy | 3-City Mean Waiting (s) | 3-City System Veh-Hours | Completion Ratio |
| :--- | ---: | ---: | ---: |
| `oracle_gp` | 105.63 | 424.15 | 0.9175 |
| `oracle_mp` | 100.07 | 417.62 | 0.9232 |
| `oracle_sagp_light` | 105.63 | 424.15 | 0.9175 |
| `oracle_sagp_strong` | 101.13 | 410.01 | 0.9277 |
| `oracle_gp_hyst` | 103.87 | 419.11 | 0.9233 |
| `cons_gp` | 149.94 | 488.01 | 0.8713 |
| `cons_mp` | 140.80 | 470.36 | 0.8835 |
| `cons_sagp_light` | 149.78 | 487.73 | 0.8714 |
| `cons_sagp_strong` | 144.72 | 481.86 | 0.8787 |
| `cons_gp_hyst` | 145.51 | 471.25 | 0.8707 |

## Per-Scenario Mean Waiting Time (s) on Dev Seeds

| Scenario | `oracle_gp` | `oracle_sagp_light` | `oracle_sagp_strong` | `oracle_gp_hyst` | `cons_gp` | `cons_sagp_light` | `cons_sagp_strong` | `cons_gp_hyst` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jinan_3x4_real` | 93.73 | 93.73 | 94.61 | 95.15 | 142.02 | 142.02 | 144.27 | 145.84 |
| `jinan_3x4_real_2000` | 90.81 | 90.81 | 90.36 | 89.67 | 143.94 | 143.94 | 145.39 | 145.47 |
| `jinan_3x4_real_2500` | 88.16 | 88.16 | 88.53 | 90.66 | 142.39 | 142.39 | 140.76 | 141.33 |
| `la_1x4` | 197.97 | 197.97 | 190.06 | 188.25 | 282.14 | 282.14 | 268.30 | 254.57 |
| `saltlake_400s_peak` | 45.18 | 45.18 | 33.85 | 52.28 | 36.87 | 35.84 | 31.91 | 63.85 |
| `saltlake_state_peak` | 10.85 | 10.85 | 10.51 | 10.79 | 12.90 | 12.97 | 12.85 | 11.61 |

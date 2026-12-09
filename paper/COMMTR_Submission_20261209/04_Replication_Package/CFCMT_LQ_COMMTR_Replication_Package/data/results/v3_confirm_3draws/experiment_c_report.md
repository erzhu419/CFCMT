# Experiment C: Three Independent Adaptation Draws (`d = 0, 1, 2`, Nested `Y_{s,d}`)

- **Draws**: `[0, 1, 2]`
- **Collapse Threshold**: `completion_ratio < 0.50`

| Policy | Mean Wait (s) | Between-Draw SD (s) | Worst-Draw Wait (s) | Delta vs B=0 (s) | Collapse Draws | d0 Wait | d1 Wait | d2 Wait |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfcmt_lq_fs30m_mp` | 190.99 | 18.86 | 212.77 | +11.73 | 3/3 | 180.17 | 180.02 | 212.77 |
| `cfcmt_lq_fs60m_sagp` | 207.35 | 9.84 | 217.39 | +9.65 | 3/3 | 217.39 | 197.72 | 206.95 |
| `target_only_lq_fs30m_mp` | 249.40 | 60.29 | 317.42 | +70.14 | 3/3 | 317.42 | 228.26 | 202.52 |
| `target_only_lq_fs30m_sagp` | 285.21 | 41.30 | 332.40 | +87.51 | 3/3 | 332.40 | 255.61 | 267.62 |

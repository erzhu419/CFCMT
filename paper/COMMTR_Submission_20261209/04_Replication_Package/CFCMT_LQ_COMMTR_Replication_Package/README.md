# CFCMT-LQ — COMMTR Official Replication Package

**Article:** *Causal-factored latent queue transfer for zero-shot cross-city traffic signal control under sparse connected-vehicle observation*  
**Journal:** *Communications in Transportation Research* (COMMTR, ISSN: 2097-5023)  
**Authors:** Yifan Zhang, Haoming Li, Liang Zheng (corresponding author, `zhengliang@csu.edu.cn`), Qifan Zhang

---

## 1. Package Overview & Structure

This self-contained replication package contains **no proprietary or confidential restrictions** and enables COMMTR replication editors and readers to (A) verify **100% of all tables, statistical tests, and 600-dpi figures** in under 10 seconds on any standard CPU machine without SUMO, and (B) rerun the **complete microscopic SUMO 1.22.0 simulation, offline training, and closed-loop multi-city evaluation pipeline** from scratch using the bundled 14 urban scenarios.

```text
CFCMT_LQ_COMMTR_Replication_Package/
├── README.md                          # This guide
├── requirements.txt                   # Pinned Python dependencies (pip)
├── environment.yml                    # Conda environment specification
├── code/
│   ├── cf_h2o/sumo_runtime.py         # Node-portable Eclipse SUMO runtime helper
│   └── experiments/tsc_latent_queue_transfer_20261203/
│       ├── cfcmt_lq_model.py          # 48-feat deconfounded causal heads, anchors, sandwich projection, Red-Gated EB
│       ├── lane_features.py           # 1-Hz causal CV observer, nested hash Eq. (1), shockwave & conservation queues
│       ├── route_a_pipeline.py        # End-to-end collect -> fit -> eval -> Exp C / Exp D orchestrator
│       ├── scenario_registry.py       # 14-scenario resolver & disjoint seed partition guards
│       ├── stage0_dev_diagnostic.py   # Stage-0 diagnostic pipeline
│       ├── stats_audit.py             # Paired block sign-flip, step-down Holm, 10k bootstrap CIs, Wilcoxon checks
│       ├── run_route_a_remote.sh      # Cluster execution launcher
│       └── tests/                     # 25 automated unit & regression tests (pytest)
├── data/
│   ├── results/                       # 33 sealed SUMO 1.22.0 JSON & Markdown ledgers (all 5,520 cells / 6,000 records)
│   ├── sumo_scenarios/                # All 14 SUMO 1.22.0 urban networks (8 source + 6 target; 11.68 MB uncompressed)
│   └── DATA_MANIFEST.json             # SHA-256 inventory (including archival 29 .npz datasets & 128 .pkl models on ETS-Data)
└── scripts/
    ├── reproduce_all_tables_and_figures.py  # 1-command verification of ALL tables + regeneration of ALL 600-dpi figures (<10 s)
    ├── generate_commtr_figures.py           # 600-dpi COMMTR figure & Graphical Abstract generator
    └── run_full_sumo_pipeline.sh            # Full end-to-end SUMO 1.22.0 simulation, fitting, and evaluation script
```

> **Note on Pre-Generated Binary Datasets & Models (Full ETS-Data Archive):**  
> The full archival deposition on **ETS-Data** (`https://ets-data.sciopen.com`) additionally bundles all **29 pre-generated `.npz` feature/label datasets** (`data/datasets/`, 666 MB) and **128 pre-trained `.pkl` HistGradientBoostingRegressor models** (`data/models/`, 200 MB) across all 5 penetration levels ($p_{\mathrm{CV}} \in \{5\%,10\%,20\%,50\%,100\%\}$) and all 3 Experiment C adaptation draws ($d_0, d_1, d_2$). Every `.npz` and `.pkl` artifact can also be deterministically regenerated from scratch via `scripts/run_full_sumo_pipeline.sh`.

---

## 2. Quick-Start Verification (< 10 Seconds, CPU-Only, No SUMO Needed)

### Step 1: Install Python dependencies (Python 3.10+)
```bash
pip install -r requirements.txt
```

### Step 2: Run the 25 automated unit & mechanism regression tests
```bash
OMP_NUM_THREADS=2 PYTHONPATH=code pytest -q code/experiments/tsc_latent_queue_transfer_20261203/tests/
```
Expected result: **`25 passed`** (verifying conditional physical sandwich feasibility Theorem 1, 5-column static-geometry exclusion / exact 48-feature parent union, deterministic nested CV hashing, and Red-Gated EB 5% OOF admission).

### Step 3: Verify ALL manuscript/ESM tables and regenerate ALL 600-dpi figures
```bash
python3 scripts/reproduce_all_tables_and_figures.py
```
Expected result:
- Strictly asserts numerical agreement with every headline claim in the manuscript (`159.48 s`, `490.62 veh-h`, `86.79%`, `1/20 LA collapse`, sequential ablation `260.76 -> 197.91 -> 159.48 s`, Cohort B `6/8` Holm $p < 0.05$, Exp C SD `18.86 s vs. 60.29 s`, Exp D monotonic `208.44 -> 103.95 s`).
- Writes reproduced CSV tables to `reproduced_outputs/tables/` (`Table2_main_20seed_closed_loop.csv`, `Table3_statistical_inference.csv`).
- Regenerates all 600-dpi LZW-compressed TIFF figures (`Fig1.tif`–`Fig5.tif`, `FigS1.tif`, and `Graphical_Abstract_COMMTR.tif`) to `reproduced_outputs/figures/`.

---

## 3. Mapping From Files to Paper Tables & Figures

| Manuscript / ESM Item | Sealed Data Source (`data/results/...`) | Reproduction Script |
|---|---|---|
| **Table 1 & Fig. 2(a)** (48-feat causal parents) | `code/.../cfcmt_lq_model.py` (`CAUSAL_PARENTS_*`) | `scripts/generate_commtr_figures.py` |
| **Table 2 & Fig. 3** (Main 20-seed 2,880-cell benchmark) | `v3_confirm_virgin_20seed/closed_loop_summary.json` | `scripts/reproduce_all_tables_and_figures.py` |
| **Table 3 & Fig. 4** (Confirmatory stats, ablation, Cohort B) | `v3_confirm_virgin_20seed/closed_loop_summary.json` | `scripts/reproduce_all_tables_and_figures.py` |
| **Fig. 5 & Table S4(b)** (Exp D: 5%–100% CV sweep) | `v3_confirm_penetration/exp_d_p{5,10,20,50,100}_summary.json` | `scripts/reproduce_all_tables_and_figures.py` |
| **Fig. 2(b)–(c) & Table S2** (Offline 3-city RMSE) | `v3_pilot_dev/offline_model_audit.json` | `scripts/reproduce_all_tables_and_figures.py` |
| **Fig. S1 & Table S4(a)** (Exp C: 3 disjoint draws) | `v3_confirm_3draws/draw_d{0,1,2}_summary.json`, `experiment_c_summary.json` | `scripts/reproduce_all_tables_and_figures.py` |
| **Table S3** (Family 3 LA & Cohort A details) | `v3_confirm_virgin_20seed/closed_loop_summary.json` | `scripts/reproduce_all_tables_and_figures.py` |

---

## 4. Full End-to-End SUMO 1.22.0 Simulation Replication

### Prerequisites
- **Eclipse SUMO 1.22.0** (`sumo --version` should report `1.22.0` to guarantee exact floating-point trajectory parity; install via `pip install eclipse-sumo==1.22.0` or official Ubuntu PPA).
- Recommended hardware: 8–16 CPU cores, 16 GB RAM (no GPU required).

### Run full pipeline for default $p_{\mathrm{CV}} = 10\%$
```bash
bash scripts/run_full_sumo_pipeline.sh --p-cv 0.10 --workers 8 --eval-split virgin --confirmation-mode main_20seed
```
This script resolves all 14 bundled scenarios directly from `data/sumo_scenarios/`, collects the 16-h passive source trajectories and target adaptation logs into `./work_run/data/`, fits all 16 model variants (including `CFCMT-LQ`, `Deconf-Dense`, `Dense-LQ`, `Source-Placebo`, and `Target-Only`), executes closed-loop microscopic evaluations with `--time-to-teleport -1`, and writes aggregated JSON/Markdown summaries into `./work_run/results/`.

---

## 5. License & Contact

- Code is released under the **MIT License**; accompanying datasets deposited in **ETS-Data** are shared under **CC0 / CC BY 4.0** in compliance with COMMTR policy.
- Corresponding author: Prof. Liang Zheng (`zhengliang@csu.edu.cn`); Lead technical contact: Yifan Zhang (`204201048@csu.edu.cn`).

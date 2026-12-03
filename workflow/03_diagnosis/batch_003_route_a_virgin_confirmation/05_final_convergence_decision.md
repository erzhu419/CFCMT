# Round 3 Final Code-Hub Convergence Decision (`Neon PI`)

- **Frozen Execution Code Commit**: `45d02f640888b00984900203a67a980bed4ff404` (`git diff 45d02f64..HEAD -- '*.py' '*.sh'` = empty)
- **Branch**: `auto/route-a-latent-queue`
- **Status**: **`CODE_STAGE_COMPLETE`** — Ready for immediate handoff to **`paper-writing-relay`**

## Dual-Model Convergence Summary

1. **Tier-1 Codex (`gpt-6.2-sol ultra read-only`, `02_codex_audit.md` + `04_codex_reconcile.md`)**:
   - **`P0_COUNT: 0`** confirmed twice independently.
   - Verified 100% completeness and field-level integrity of all three confirmation matrices: Main (`2,880` cells = `2,760` Route-A + `120` exact frozen Phase-3 RL), Experiment C (`720` cells), Experiment D (`2,400` cells; `480` shared `0.10` cells match Main Sub-Cohort A field-for-field) $\to$ **`6,000` receipt rows / `5,520` distinct cells / `5,400` newly evaluated non-frozen cells**, all recording **`SUMO 1.22.0`**, zero duplicates, zero non-finite values, zero `.npz`/`.pkl`/`.pt` files in tracked/local Route-A results, and **`25/25` pytest passed**.
   - All 64 frozen endpoint entries across Families 1–3 and Sub-Cohorts A/B, all 25 policy rows, all LA collapse counts (`completion_ratio < 0.50`), and all exploratory per-city/Wilcoxon statistics reproduced verbatim. The final three prose/table-completeness polish items noted in `04_codex_reconcile.md` (full verbatim Sub-Cohort A/B tables in `01_handoff.md`, `100,000` MC sign-flip & `0.8370` rounding precision, and qualified Gate 1/4/5 labels in `ROADMAP.md` Section 5) have been applied verbatim.
2. **Tier-2 ChatGPT Web (`6 Pro` Max, `03_web_diagnosis.md`)**:
   - **`VERDICT: code_stage_complete`**, **`P0_COUNT: 0`**, **`P1_COUNT: 0`**, **`GOAL_ACHIEVED: true`**.
   - Endorsed freezing `45d02f64`, closing the Route-A Code Hub without reopening virgin seeds, and transitioning directly to `paper-writing-relay` under the 10-point frozen paper blueprint and claim-boundary contract.

## Frozen Paper-Handoff Contract (For `paper-writing-relay`)
1. **Primary Theoretical & Operational Headline**: `cfcmt_lq_b0_mp` (zero-shot `B=0`, zero target labels, zero control-law hyperparameters) — `159.48 s` 3-city wait, `490.62 veh-h`, `0.8679` completion, `1/20` (5%) LA collapses (tying `oracle_sagp`).
2. **Core Mechanistic Contribution**: Near-factorial 3-step isolation (`Dense-MP 260.76 s [19/20 LA collapses]` $\to$ `Deconf-Dense-MP 197.91 s [4/20]` $\to$ `CFCMT-LQ B=0 MP 159.48 s [1/20]`) trained on `16` passive source sim-hours (`state_restores = 0`).
3. **Strict Statistical Honesty Hierarchy**:
   - Report all pre-registered Families 1–3 verbatim including non-significant tests (`2/8` Family 1, `0/2` Family 2, `0/6` Family 3 LA superiority, `0/4` LA `+5 s` NI checks).
   - Report globally-untouched Sub-Cohort B (`6/8` Holm `p < 0.021`, `0/10` LA collapses) as pre-registered replication; report per-city Holm (`8/8` Jinan `p = 1.53e-5`, `6/8` Salt Lake `p = 1.53e-5–0.0268`) and 8-pair Holm-adjusted Wilcoxon (`5/8` significant, `cons_gp p = 0.0219`, `deconf_dense p = 0.0377`) explicitly as exploratory complementary estimands.
4. **Few-Shot Adaptation Positioning**: Honestly position Red-Gated Empirical-Bayes adaptation as an optional bounded calibration layer (`3.20×` lower between-draw SD / `10.22×` lower variance than matched 30-min Target-Only MP, `4/30` vs `16/30` LA collapses) while highlighting true zero-shot `B=0` superiority overall.
5. **Prominent Penetration Result**: Experiment D strictly monotonic across all 5 nested CV levels (`208.44 -> 179.26 -> 155.70 -> 116.21 -> 103.95 s`), beating `cons_mp` at 5/5 levels (`-82.25` to `-18.00 s`) and converging within `+2.32 s` (`+0.35 s` for `fs60m_sagp`) of `oracle_mp` (`101.63 s`) at `p_cv = 1.00`.

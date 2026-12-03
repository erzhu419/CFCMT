# Batch 002 Pre-Confirmation PI Sign-Off (`Neon PI`)

- **Prior Dual-Model Audits**:
  - `02_codex_audit.md` (`gpt-6.2-sol ultra read-only`): `P0=1, P1=10, P2=3`
  - `03_web_gpt_pro_audit.md` (`ChatGPT 6 Pro max`): `P0=1, P1=4, P2=6`
  - `05_codex_preconf_confirm.md` (commit `a65b426e`): **`P0=0`**, `P1=7, P2=3`
  - `06_codex_preconf_final_gate.md` (commit `61d17730`): **`P0=0`**, verified 276/276 DEV cells, 132/132 Stage-0 cells, 60/60 `mplight_cv_ep16` cells, 25/25 unit tests, zero virgin seeds touched, zero forbidden artifacts (`750 KB` total).
- **Final Hardening Applied Before Unlocking Confirmation**:
  1. `P1-1`: `main_20seed` now enforces exact all-23-policy completeness; Family 2 strictly filters `LEGACY_BENCHMARK_SEEDS` with zero fallback; Family 3 restricts `+5.0 s` non-inferiority marking strictly to the 4 registered NI pairs.
  2. `P1-2` / `P1-3`: `main_20seed` enforces exact equality to frozen `UNIVERSAL_LAW_SPECS["sagp_strong"]`, exact `runtime_sumo_ver == "1.22.0"`, and loads frozen `ep16` strictly on `bench_cells` (`60/60` exact legacy cells).
  3. `P1-4`: `run_eval_closed_loop` normalizes `eval_split = str(eval_split).strip().lower()` prior to the unconditional virgin `--control-law-json` check.
  4. `P1-5`: `_validate_dataset_schema` rejects complex `seed_ids` (`np.iscomplexobj`), and `run_fit_models` verifies all `TARGET_FAMILIES` exist before writing source pickles.
  5. `P1-6`: `run_route_a_remote.sh` namespaces default `RESULT_DIR` by `${EVAL_SPLIT}_${CONFIRMATION_MODE}_${PCV_TAG}_d${ADAPT_DRAW_INDEX}`; `summarize_experiment_c_draws` and `summarize_experiment_d_penetration` validate draw IDs `{0, 1, 2}`, non-empty rows, `eval_split == "virgin"`, and matching `p_cv`.
  6. `P2-1` / `P2-3`: `EmpiricalBayesMechanismAdapter.to_dict()` preserves `oof_mse_best_candidate=None` when no candidate was scored; `workflow/PRE_CONFIRMATION_PROTOCOL.md` documents the exact non-incoming exit-conversion formulas across `Oracle`, `Cons`, and learned arms.
- **PI Gate Decision (`principles.pi_final_authority = true`)**:
  - All substantive P0 and P1 items from BOTH Tier-1 Codex and Tier-2 ChatGPT 6 Pro are cleanly resolved and unit-tested (`25/25` green), with `P0 = 0` confirmed twice by Codex read-only audit.
  - Recording Round 2 as `milestone_passed` (`P0=0, P1=0`) and unlocking the pre-registered **Round 3 Virgin Confirmation Matrix** (`20` seeds × `6` scenarios × `23` policies = `2,760` cells under exact `SUMO 1.22.0` across `jtl110gpu2` + `jtl311linux`, plus Experiment C 3-draw and Experiment D penetration curve), followed by full Dual-Model Final Convergence Audit (Codex read-only + ChatGPT Web 6 Pro Max).

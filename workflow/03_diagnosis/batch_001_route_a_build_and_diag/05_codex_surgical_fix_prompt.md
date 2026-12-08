# Surgical Fix Contract — Route-A CFCMT-LQ (Round 1)

You are executing a **tightly scoped surgical fix** under Neon Coordinator's approved triage (`workflow/03_diagnosis/batch_001_route_a_build_and_diag/04_triage_decision.md`).

## Allowed File Whitelist (STRICT — Do NOT edit ANY file outside this directory!)
ONLY modify files inside:
- `/home/erzhu419/mine_code/CFCMT/experiments/tsc_latent_queue_transfer_20261203/`

Do NOT edit `workflow/ROADMAP.md`, `cf_h2o/`, `experiments/tsc_partial_cv_pilot_20261118/`, or `paper/`. Do NOT change the core research thesis or add unapproved thresholds.

## Approved Defect Fixes (Fix ALL 10 Items Cleanly!)
1. **P0-2 (Oracle-GP shared-inlet outgoing-lane parity)**:
   - Update `select_phase_from_lane_estimates` in `cfcmt_lq_model.py` so that when `lane_down_occ` (and `lane_down_q`) contains outgoing-lane keys (`out_lane` from active green `link_group[0][1]`), it averages ONLY over the unique outgoing lanes served by the candidate phase's green links for each `in_lane` (matching `_oracle_gp_phase` in `experiments/tsc_partial_cv_pilot_20261118/phase0_sensor_gap.py:94-138` bit-for-bit, even when one incoming lane serves multiple movements!). When `lane_down_occ` is incoming-lane-keyed (partial-CV estimators), keep existing incoming-lane lookup behavior.
   - Update `_query_ground_truth_lane_arrays` in `stage0_dev_diagnostic.py` (and its callers in `stage0_dev_diagnostic.py` and `route_a_pipeline.py`) to return outgoing-lane-keyed `out_occ_cache` and `out_q_cache` for `oracle_*` phase selection so `oracle_gp` matches `_oracle_gp_phase` bit-for-bit on shared inlets!
   - Add a regression test in `tests/test_cfcmt_lq_core.py` with a shared inlet serving `Gr` (exit occ 80%) and `rG` (exit occ 0%), asserting bit-for-bit parity with `_oracle_gp_phase`.
2. **P0-3 (Fix moving-demand OOF CV leakage in `adapt_few_shot`)**:
   - In `cfcmt_lq_model.py`, compute fold-wise OOF halted predictions `oof_halted_pred` inside `adapt_few_shot` (where each fold's halted predictions come strictly from a halted adapter fitted on THAT fold's training split!), and use `oof_halted_pred` to compute the coupled moving upper bound strictly during `moving` OOF CV. Only after `moving`'s `lambda_m` is selected from clean OOF CV, refit `moving` on all adaptation rows using the full halted fit.
   - Add a regression test in `tests/test_cfcmt_lq_core.py` verifying that mutating ONLY a held-out seed's `y_halted` does NOT change that held-out seed's moving validation upper bound or OOF score!
3. **P0-4 (Joint capacity sandwich projection)**:
   - In `cfcmt_lq_model.py`, enforce `ub_halted_eff = np.maximum(lb_halted, ub_halted - lb_moving)` BEFORE clipping `n_halted`, then clip `n_moving` to `[lb_moving, np.maximum(lb_moving, ub_halted - n_halted)]`. This guarantees `n_halted + n_moving <= lane_cap` whenever `lb_halted + lb_moving <= lane_cap`!
   - Add a regression test with `cap=10, lb_moving=2` and extreme positive halted residual verifying `n_halted <= 8` and `n_halted + n_moving <= 10`.
4. **P1-1 (Few-shot budget/holdout isolation & multi-scenario normalization)**:
   - In `route_a_pipeline.py`:
     - In `slice_dataset_by_budget_minutes`, normalize cutoff by `n_streams = len(unique((scenario_id, seed_id)))` (so `budget_min` is exact total passive rollout-minutes across the city's scenarios and seeds!), raise `ValueError` if mask is empty (NEVER silently fall back to full dataset!).
     - In `run_fit_models`, assert strict temporal disjointness (`train_epochs.max() < eval_epochs.min()` whenever both exist) and require `>= 2` unique `group_ids` (seeds) for 2-fold seed OOF CV (raising clear `ValueError` if single-seed split would violate holdout isolation unless explicitly disabled in synthetic unit test).
5. **P1-3 (Capacity-matched & consistent `DenseH2OLatentQueueEstimator`)**:
   - Refactor `DenseH2OLatentQueueEstimator` in `cfcmt_lq_model.py` to fit **3 capacity-matched HGB residual heads** (`halted`, `moving`, `down_occ`) ALL taking the full concatenated `X_dense` feature matrix, with the EXACT same domain-balanced weights, hyperparameters, joint physical sandwich projection, and `reconstruct_effective_lane_demand` as `FactoredLatentQueueEstimator`! Thus the ONLY difference between `CFCMT-LQ` and `Dense-H2O-LQ` is causal parent factorization, and `q_eff` is always 100% consistent with `(n_halted, n_moving)`.
6. **P1-4 (Collision-free resume checkpoints)**:
   - In `stage0_dev_diagnostic.py`, include `_p_tag(p_cv)` in checkpoint dir & filename AND validate loaded checkpoint metadata (`part`, `scenario`, `seed`, `p_cv`, `policy`).
   - In `route_a_pipeline.py`, include a deterministic 12-hex SHA-256 fingerprint of `(policy, p_cv, pressure_cfg, model_file_sha256_or_none)` in each closed-loop cell checkpoint filename and validate metadata on load.
7. **P1-5 (`run_route_a_remote.sh` exit code & working directory & CLI flags)**:
   - Fix `daemon_wait` to capture and exit with the child's exact exit status (`wait "$PID"; EXIT_CODE=$?; exit "$EXIT_CODE"`), default `MODE=${1:-inner}` (so `scheduler` runs `exec` directly with clean exit code & `SCHEDULEURM_PROGRESS`!), `cd "$CODE_ROOT"` before `exec "$PY" -m ...`, and support optional `ADAPT_DRAW_INDEX` & `EXPANDED_VIRGIN_COUNT` env vars (defaulting to `-1` and `0`).
8. **P1-6 (Nested directory guard & stage-scoped result caps)**:
   - In `scenario_registry.py`, update `validate_data_and_result_dirs` to reject ANY parent/child nesting (`r_dir.is_relative_to(d_dir)` or `d_dir.is_relative_to(r_dir)`).
   - In `stage0_dev_diagnostic.py`, audit ONLY Stage-0's own output files against `MAX_STAGE0_RESULT_BYTES` (and still forbid `.npz`/`.pkl` anywhere in `result_dir`). In `scenario_registry.py`, allow `max_total_bytes` up to `1024 * 1024` (1 MiB) for expanded 20-seed evaluations while keeping standard pilot default at `512 * 1024` (500 KiB) and strictly forbidding `.npz`/`.pkl`.
9. **P1-7 & P2-1 (`NaN` guard & `1e-8` sum tolerance parity in `stats_audit.py`)**:
   - In `paired_block_sign_flip_and_bootstrap`, assert `np.all(np.isfinite(b))` for every block (raise `ValueError` on `NaN`/`inf` — NEVER return fake `p=0.0`!).
   - Match `paired_comparisons.py`'s exact `1e-8` tolerance on sums (or equivalent `1e-8 / n` scaling so exact sign-flip comparisons match `paired_comparisons.py` bit-for-bit on near-ties!).
10. **P1-8 (Offline `Cons-GP` comparison & frozen `MPLight-CV ep16` hook)**:
    - In `route_a_pipeline.py` `run_fit_models`, compute & record exact `cons_gp_estimator` offline errors (using `compute_physics_baseline_estimates` formula on holdout) alongside `physics_anchor` in `offline_model_audit.json`.
    - In `route_a_pipeline.py` `run_eval_closed_loop`, add optional `--frozen-rl-json` CLI arg (default `None`) that loads matching `(scenario, seed, policy)` rows for `mplight_cv_ep16` / `transfer_mplight_cv_ep2` and appends `mplight_cv_ep16` to the Holm comparator list when present on matching virgin seeds!

## Verification Required Before Returning
1. Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v experiments/tsc_latent_queue_transfer_20261203/tests/` and confirm **100% pass** (including all new regression tests!).
2. Run `bash -n experiments/tsc_latent_queue_transfer_20261203/run_route_a_remote.sh`.
3. Do NOT commit or push (Neon verifies `git diff` and commits). Return a concise list of modified files, exact test count/runtime, and proof each of the 10 items is resolved.

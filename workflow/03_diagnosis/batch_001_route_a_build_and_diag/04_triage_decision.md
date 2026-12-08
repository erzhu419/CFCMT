# Neon Triage Decision — Round 1 (`batch_001_route_a_build_and_diag`)

## Audit Source
- Codex Tier-1 (`gpt-6.2-sol`, `ultra`, `read-only`) on commit `154e5c0a1ba9` (`02_codex_audit.md`).
- Reported: `P0=4`, `P1=8`, `P2=2`, `verdict=needs_targeted_fix`.

## Triage Rulings (Neon PI Final Authority)
1. **P0-1 (`SafePhaseExecutor` internal junction clearance)**: **Overruled / Clarified in `ROADMAP.md`**. Checking internal junction occupancy strictly for clearance extension (NOT phase scoring) is the identical shared safety contract used across all 19 baselines in the frozen *IEEE T-ITS* manuscript (`main.tex` lines 46, 101). `workflow/ROADMAP.md` has been updated to state this explicitly; no code change needed.
2. **P0-2 (Oracle-GP shared-inlet outgoing-lane averaging parity)**: **ACCEPTED (Genuine P0)** -> Fix in `cfcmt_lq_model.py`, `stage0_dev_diagnostic.py`, `route_a_pipeline.py` + add shared-inlet parity unit test.
3. **P0-3 (Moving-demand OOF CV uses full-refit halted bound)**: **ACCEPTED (Genuine P0 CV leak)** -> Fix in `cfcmt_lq_model.py` to pass strictly fold-wise OOF halted predictions into moving CV + add unit test.
4. **P0-4 (Physical sandwich allows `n_halted + n_moving > cap` when `lb_h + lb_m <= cap`)**: **ACCEPTED (Genuine P0 invariant bug)** -> Fix joint cap `ub_halted_eff = max(lb_halted, ub_halted - lb_moving)` in `cfcmt_lq_model.py` + add unit test.
5. **P1-1 (Few-shot budget/holdout isolation & multi-scenario normalization)**: **ACCEPTED** -> Fix empty-mask error, strict `train < 1860 <= eval` disjoint assertion, and `(n_seeds * n_scenarios)` normalization in `route_a_pipeline.py` & `cfcmt_lq_model.py`.
6. **P1-2 (M2 anchor `5.0 m` doc mismatch)**: **Resolved in `ROADMAP.md`** (5.0 m matches SUMO vehicle occupancy).
7. **P1-3 (Dense-H2O capacity/anchor/q_eff consistency)**: **ACCEPTED** -> Upgrade `DenseH2OLatentQueueEstimator` to **3 capacity-matched HGB heads on `X_dense`** predicting `(halted, moving, down_occ)` with identical sandwich projection & `reconstruct_effective_lane_demand` so the ONLY difference vs `CFCMT-LQ` is causal parent factorization!
8. **P1-4 (Resume checkpoint cache key collisions)**: **ACCEPTED** -> Include `p_cv` in Stage-0 checkpoint keys and config/model SHA-256 fingerprint in closed-loop checkpoint keys; validate metadata on resume.
9. **P1-5 (`run_route_a_remote.sh` exit code & `CODE_ROOT` & CLI exposure)**: **ACCEPTED** -> Fix `wait "$PID"` exit propagation, default `MODE=inner` for scheduler compatibility (keeping `daemon_wait` fixed), `cd "$CODE_ROOT"`, and expose optional `ADAPT_DRAW_INDEX` / `EXPANDED_VIRGIN_COUNT`.
10. **P1-6 (Nested dir guard & stage-scoped result caps)**: **ACCEPTED** -> Reject nested `data_dir`/`result_dir` in `validate_data_and_result_dirs`; scope Stage-0 results to dedicated subdir (`results/stage0_dev`) and bump expanded 20-seed cap gracefully while enforcing zero `.npz`/`.pkl` in `--result-dir`.
11. **P1-7 & P2-1 (`NaN` guard in `stats_audit.py` & `1e-8` sum tolerance parity)**: **ACCEPTED** -> Reject non-finite values in `paired_block_sign_flip_and_bootstrap` and match `paired_comparisons.py` `1e-8` tolerance on sums.
12. **P1-8 (Offline `Cons-GP` comparison & frozen `MPLight-CV ep16` hook)**: **ACCEPTED** -> Add explicit `cons_gp_estimator` metrics in `offline_model_audit.json` and optional `--frozen-rl-json` comparator loading in `eval_closed_loop`.

## Execution Routing (Decision 2B)
All accepted defects are localized mathematical, leakage, serialization, and hygiene bugs -> route to **Codex (`gpt-6.2-sol`, `ultra`, `workspace-write`)** under strict file whitelist, then run independent Neon verification + clean `read-only` confirmation pass before opening Stage-0 / Pilot on the remote cluster.

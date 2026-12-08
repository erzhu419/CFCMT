# Post-Build Forensic Code & Hygiene Audit — Route-A CFCMT-LQ (Round 1)

You are conducting a **strict, read-only local forensic code audit** on the newly implemented Route-A package under `/home/erzhu419/mine_code/CFCMT/experiments/tsc_latent_queue_transfer_20261203/` before we launch the Stage-0 dev diagnostic and multi-city pilot on our remote SUMO cluster.

## Audit Scope (STRICTLY Read-Only; Local Code & Math Facts Only)
Read `/home/erzhu419/mine_code/CFCMT/workflow/ROADMAP.md` and inspect ALL files in `/home/erzhu419/mine_code/CFCMT/experiments/tsc_latent_queue_transfer_20261203/`:
- `lane_features.py`
- `cfcmt_lq_model.py`
- `scenario_registry.py`
- `stage0_dev_diagnostic.py`
- `stats_audit.py`
- `route_a_pipeline.py`
- `run_route_a_remote.sh`
- `tests/test_cfcmt_lq_core.py`
- `tests/test_route_a_pipeline_unit.py`

Cross-check against existing frozen references:
- `experiments/tsc_partial_cv_pilot_20261118/cv_sensor.py`
- `experiments/tsc_partial_cv_pilot_20261118/phase0_sensor_gap.py`
- `experiments/tsc_partial_cv_pilot_20261118/run_phase3_remote.sh`
- `paper/CFCMT_TITS_PartialCV_20261119/figure_source/paired_comparisons.py`

## Concrete Forensic Checklist (Check Every Item Rigorously!)
1. **Strict Partial-CV Non-Leakage**:
   - Can any deployed partial-CV policy (`cons_*`, `cfcmt_lq_*`, `dense_h2o_lq_*`, `target_only_lq_*`, `source_placebo_lq_*`) ever read unequipped vehicle data or `sumo_api` during deployment feature extraction or action selection?
   - Check `eval_closed_loop_cell_worker` and `run_stage0_cell_worker`: verify `observer` uses `p_cv` (not `1.0`) for all non-oracle policies and `PartialCvObserver` only queries equipped CVs.
2. **Physical Formula & Control-Law Parity**:
   - Check `reconstruct_effective_lane_demand`, `compute_physics_baseline_estimates`, `select_phase_from_lane_estimates`, and `_compute_partial_cv_down_q`.
   - Does `exact_gp` with Oracle ground truth match `_oracle_gp_phase` bit-for-bit (including shared lanes, outgoing lane averaging, and tie-breaking)?
   - Does `compute_physics_baseline_estimates` + `exact_gp` match `conservation_gp` in `cv_sensor.py` (or flag any subtle discrepancy in `0.35 * halted` vs `moving` or `down_occ` aggregation)?
   - Are physical sandwich bounds enforced consistently across `FactoredLatentQueueEstimator`, `DenseH2OLatentQueueEstimator`, `TargetOnlyLatentQueueEstimator`, `SourcePlaceboLatentQueueEstimator`, and `EmpiricalBayesMechanismAdapter`?
3. **Zero Seed / Data Leakage & Few-Shot Split Hygiene**:
   - Check `stage0_dev_diagnostic.py` virgin-seed guard (`920xxx`/`930xxx`).
   - Check `route_a_pipeline.py` `slice_dataset_by_budget_minutes` vs `eval_mask` (`epochs >= WARMUP_SEC + 1800.0`) and `adapt_few_shot` 2-fold OOF splitting by `seed_ids` — any boundary overlap, label leakage, or edge case when only 1 seed is present?
   - Check `SourcePlaceboLatentQueueEstimator`: does it genuinely permute source residual labels within domain while holding features & capacity matched?
4. **Statistical & Remote Execution Integrity**:
   - Check `stats_audit.py`: does `paired_block_sign_flip_and_bootstrap` match `paired_comparisons.py` for both `dev` (2 seeds) and `virgin` (10 LA/Jinan + 10 Salt Lake seeds), including panel weighting (`la+jinan` 2/3 weight vs `saltlake` 1/3 weight — VERIFY THIS CAREFULLY!)?
   - Check `run_route_a_remote.sh` and `route_a_pipeline.py`:
     - Does `run_route_a_remote.sh` strictly separate `--data-dir` (heavy `.npz`/`.pkl` on server) from `--result-dir` (compact `< 500 KB` summaries)?
     - Are there any remote runtime bugs (e.g., `CODE_ROOT` vs remote synced code path, missing CLI flags, `max_workers` / pickle serialization issues across `ProcessPoolExecutor`, `stage0_dev` args mismatch)?
5. **Do NOT invent off-roadmap strategy demands**: Focus strictly on concrete code bugs, leakage, math/stat/parity defects, or runtime blockers.

## Required Output Format
End with an explicit structured summary:
- Severity-tagged issues: `P0` (blocking bug/leak/runtime crash/math-stat error), `P1` (important), `P2` (minor)
- `new_direction_proposed`: `no` (or `yes` only if a concrete blocker requires redesign)
- `disagreement_status`: `aligned` | `minor`
- `goal_achieved`: `no` (this is pre-pilot post-build gate; live experiments have not run yet)
- `verdict`: `milestone_passed` (if `P0=0` and ready for pilot) | `needs_targeted_fix` (if `P0 > 0`)

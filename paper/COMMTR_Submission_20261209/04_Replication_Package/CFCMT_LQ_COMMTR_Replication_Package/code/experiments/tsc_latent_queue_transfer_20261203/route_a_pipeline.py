"""Route-A CFCMT-LQ end-to-end pipeline (collect, fit/adapt, closed-loop eval).

Strict Server-Data-Only Rule:
- ALL `.npz` trajectory datasets, `.pkl` models, and resume checkpoints stay strictly inside `--data-dir`.
- `--result-dir` receives only compact JSON manifests/audits and `version_report.md`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import pickle
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.tsc_latent_queue_transfer_20261203.cfcmt_lq_model import (
    AnalyticalPressureConfig,
    DeconfoundedDenseH2OLatentQueueEstimator,
    DenseH2OLatentQueueEstimator,
    FactoredLatentQueueEstimator,
    LaneStatePrediction,
    SourcePlaceboLatentQueueEstimator,
    TargetOnlyLatentQueueEstimator,
    compute_physics_baseline_estimates,
    select_phase_from_lane_estimates,
)
from experiments.tsc_latent_queue_transfer_20261203.lane_features import (
    DENSE_FEATURE_NAMES,
    DOWN_OCC_FEATURE_NAMES,
    HALTED_FEATURE_NAMES,
    MOVING_FEATURE_NAMES,
    LaneFeatureBundle,
    extract_lane_mechanism_features,
    reconstruct_effective_lane_demand,
)
from experiments.tsc_latent_queue_transfer_20261203.scenario_registry import (
    DEFAULT_EXT_TARGETS_DIR,
    DEFAULT_ROUTE_A_DATA_DIR,
    DEFAULT_ROUTE_A_RESULT_DIR,
    DEFAULT_SOURCE_SCENARIOS_DIR,
    DEFAULT_STAGED_SCENARIOS_DIR,
    MAX_RESULT_DIR_BYTES_DEFAULT,
    MAX_RESULT_DIR_BYTES_EXPANDED,
    SCENARIO_TO_TARGET_FAMILY,
    SOURCE_SCENARIO_DOMAINS,
    SOURCE_SEEDS,
    TARGET_FAMILIES,
    VIRGIN_LA_JINAN_SEEDS,
    VIRGIN_SALTLAKE_SEEDS,
    audit_result_dir_hygiene,
    resolve_adaptation_seeds,
    resolve_source_scenarios,
    resolve_target_scenarios,
    target_eval_seeds_for_split,
    validate_data_and_result_dirs,
)
from experiments.tsc_latent_queue_transfer_20261203.stage0_dev_diagnostic import (
    CONTROL_INTERVAL_SEC,
    DURATION_SEC,
    UNIVERSAL_LAW_SPECS,
    WARMUP_SEC,
    _compute_partial_cv_down_q,
    _query_ground_truth_lane_arrays,
)
from experiments.tsc_latent_queue_transfer_20261203.stats_audit import (
    build_city_summary_tables,
    build_pre_registered_confirmation_audits,
    paired_three_city_audit,
    render_experiment_c_report_md,
    render_experiment_d_report_md,
    render_version_report_md,
    summarize_experiment_c_draws,
    summarize_experiment_d_penetration,
)

CLOSED_LOOP_POLICIES: tuple[str, ...] = (
    "oracle_gp",
    "oracle_mp",
    "oracle_sagp",
    "cons_gp",
    "maxred_cons_gp",
    "cons_mp",
    "cons_sagp",
    "cfcmt_lq_b0_gp",
    "cfcmt_lq_b0_mp",
    "cfcmt_lq_b0_sagp",
    "cfcmt_lq_fs30m_gp",
    "cfcmt_lq_fs30m_mp",
    "cfcmt_lq_fs30m_sagp",
    "cfcmt_lq_fs60m_mp",
    "cfcmt_lq_fs60m_sagp",
    "dense_h2o_lq_b0_mp",
    "dense_h2o_lq_b0_sagp",
    "deconf_dense_h2o_lq_b0_mp",
    "deconf_dense_h2o_lq_b0_sagp",
    "target_only_lq_fs30m_mp",
    "target_only_lq_fs30m_sagp",
    "source_placebo_lq_b0_mp",
    "source_placebo_lq_b0_sagp",
)
EXPECTED_FEATURE_WIDTHS: dict[str, int] = {
    "X_halted": len(HALTED_FEATURE_NAMES),
    "X_moving": len(MOVING_FEATURE_NAMES),
    "X_down_occ": len(DOWN_OCC_FEATURE_NAMES),
    "X_dense": len(DENSE_FEATURE_NAMES),
}
FEW_SHOT_BUDGETS_MIN: tuple[int, ...] = (15, 30, 60)
OFFLINE_ESTIMATE_KEYS = ("halted", "moving", "q_eff", "down_occ")
CONS_GP_ESTIMATES_KEY = "cons_gp_estimates"
FROZEN_RL_POLICIES = ("mplight_cv_ep16", "transfer_mplight_cv_ep2")
NPZ_ARRAY_KEYS: tuple[str, ...] = (
    "X_halted", "X_moving", "X_down_occ", "X_dense",
    "anchor_halted", "anchor_moving", "anchor_down_occ",
    "lb_halted", "lb_moving", "lb_down_occ",
    "ub_halted", "ub_moving", "ub_down_occ",
    "lane_lengths", "y_halted", "y_moving", "y_q_eff", "y_down_occ",
    "epoch_sec", "seed_ids", "scenario_ids", "domain_ids",
)


def _p_tag(p_cv: float) -> str:
    return f"p{int(round(float(p_cv) * 100))}"


VALID_CONTROL_LAWS: frozenset[str] = frozenset(("exact_gp", "spillback_gp", "max_pressure"))


def load_control_law_config(control_law_json: Path | None) -> AnalyticalPressureConfig:
    """Resolve universal SAGP control law from JSON (raw config or Stage-0 summary), fail-closed."""
    if control_law_json is None:
        return UNIVERSAL_LAW_SPECS["sagp_strong"]
    raw = json.loads(Path(control_law_json).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Control-law JSON {control_law_json} must decode to a JSON object.")
    if "recommended_universal_sagp_config" in raw:
        cfg_dict = raw["recommended_universal_sagp_config"]
    else:
        cfg_dict = raw
    if not isinstance(cfg_dict, dict) or cfg_dict.get("law") not in VALID_CONTROL_LAWS:
        raise ValueError(
            f"Invalid control-law JSON {control_law_json}: expected a valid 'law' in "
            f"{sorted(VALID_CONTROL_LAWS)} or a Stage-0 'recommended_universal_sagp_config' object."
        )
    allowed = {k: cfg_dict[k] for k in AnalyticalPressureConfig.__dataclass_fields__ if k in cfg_dict}
    return AnalyticalPressureConfig(**allowed)


def _validate_dataset_schema(
    ds: Mapping[str, np.ndarray],
    *,
    context: str,
    expected_seeds: Sequence[int] | None = None,
) -> None:
    """Fail closed if a cached NPZ has stale v2/v1 feature widths or incomplete/malformed seed provenance."""
    for key, width in EXPECTED_FEATURE_WIDTHS.items():
        if key not in ds:
            raise ValueError(f"{context}: missing required feature array {key!r}")
        arr = np.asarray(ds[key])
        if arr.ndim != 2 or int(arr.shape[1]) != width:
            raise ValueError(
                f"{context}: {key} width mismatch (expected {width}, got shape {arr.shape}). "
                "Rerun collection into a clean data directory."
            )
    if expected_seeds is not None:
        if "seed_ids" not in ds:
            raise ValueError(f"{context}: missing required 'seed_ids' array for provenance check.")
        raw_obj = np.asarray(ds["seed_ids"])
        if np.iscomplexobj(raw_obj):
            raise ValueError(f"{context}: complex seed_ids are forbidden.")
        raw_seeds = raw_obj.astype(np.float64, copy=False)
        if raw_seeds.size == 0 or not np.all(np.isfinite(raw_seeds)) or not np.all(raw_seeds == np.floor(raw_seeds)):
            raise ValueError(f"{context}: malformed or non-integer seed_ids encountered.")
        found = {int(s) for s in np.unique(raw_seeds)}
        expected = {int(s) for s in expected_seeds}
        if found != expected:
            raise ValueError(
                f"{context}: seed_ids mismatch (found {sorted(found)}, expected exact {sorted(expected)})"
            )


def _concat_npz_files(npz_paths: Sequence[Path], out_path: Path, array_keys: Sequence[str]) -> int:
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in array_keys}
    for p in npz_paths:
        with np.load(p, allow_pickle=False) as d:
            for k in array_keys:
                buckets[k].append(d[k])
    merged = {k: np.concatenate(v, axis=0) for k, v in buckets.items() if v}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **merged)
    return int(merged["y_halted"].shape[0]) if "y_halted" in merged else 0


def slice_dataset_by_budget_minutes(dataset: Mapping[str, np.ndarray], budget_min: int) -> dict[str, np.ndarray]:
    """Allocate `budget_min` total rollout-minutes equally across scenario/seed streams."""
    epochs = np.asarray(dataset["epoch_sec"], dtype=np.float64)
    streams = np.rec.fromarrays([dataset["scenario_ids"], dataset["seed_ids"]])
    n_streams = np.unique(streams).size
    if n_streams == 0:
        raise ValueError("Cannot allocate a few-shot budget to an empty passive dataset.")
    cutoff = WARMUP_SEC + float(budget_min) * 60.0 / n_streams
    mask = (epochs >= WARMUP_SEC) & (epochs < cutoff)
    if not np.any(mask):
        raise ValueError(f"No passive rows within the {budget_min}-minute budget across {n_streams} scenario/seed streams.")
    return {k: np.asarray(v)[mask] for k, v in dataset.items()}


def _dataset_to_bundle(ds: Mapping[str, np.ndarray]) -> LaneFeatureBundle:
    n = int(np.asarray(ds["X_halted"]).shape[0])
    return LaneFeatureBundle(
        lane_ids=tuple(f"l{i}" for i in range(n)),
        X_halted=np.asarray(ds["X_halted"], dtype=np.float64),
        X_moving=np.asarray(ds["X_moving"], dtype=np.float64),
        X_down_occ=np.asarray(ds["X_down_occ"], dtype=np.float64),
        X_dense=np.asarray(ds["X_dense"], dtype=np.float64),
        anchors={m: np.asarray(ds[f"anchor_{m}"], dtype=np.float64) for m in ("halted", "moving", "down_occ")},
        lower_bounds={m: np.asarray(ds[f"lb_{m}"], dtype=np.float64) for m in ("halted", "moving", "down_occ")},
        upper_bounds={m: np.asarray(ds[f"ub_{m}"], dtype=np.float64) for m in ("halted", "moving", "down_occ")},
        lane_lengths=np.asarray(ds["lane_lengths"], dtype=np.float64),
    )


def _offline_error_metrics(pred_map: Mapping[str, np.ndarray], ds: Mapping[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in OFFLINE_ESTIMATE_KEYS:
        diff = np.asarray(pred_map[k], dtype=np.float64) - np.asarray(ds[f"y_{k}"], dtype=np.float64)
        out[f"{k}_rmse"] = round(float(np.sqrt(np.mean(diff * diff))), 4)
        out[f"{k}_mae"] = round(float(np.mean(np.abs(diff))), 4)
    return out


def _prediction_arrays(pred: LaneStatePrediction) -> dict[str, np.ndarray]:
    return {"halted": pred.n_halted, "moving": pred.n_moving, "q_eff": pred.q_eff, "down_occ": pred.down_occ}


def collect_passive_rollout_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Zero-branch passive trajectory collector (`state_restores = 0`, 80/20 Cons-GP/Shockwave-GP)."""
    from cf_h2o.sumo_runtime import load_libsumo
    from cf_h2o.eval.traffic_signal_resco_phase_benchmark import _start_sumo, _tls_phase_infos
    from cf_h2o.traffic_signal.safe_phase_controller import build_safe_phase_executors
    from experiments.tsc_partial_cv_pilot_20261118.cfcmt_cv_model import build_1hop_tls_neighbors
    from experiments.tsc_partial_cv_pilot_20261118.cv_sensor import (
        PartialCvObserver,
        select_observed_pressure_phase,
    )

    scenario, domain, seed = str(task["scenario"]), str(task["domain"]), int(task["seed"])
    p_cv, out_npz = float(task["p_cv"]), Path(task["out_npz"])
    rng = np.random.default_rng(seed * 1009 + sum(ord(c) for c in scenario))
    sumo_api = load_libsumo()
    rec: dict[str, list[np.ndarray]] = {k: [] for k in NPZ_ARRAY_KEYS}
    if task.get("record_cons_gp"):
        rec[CONS_GP_ESTIMATES_KEY] = []

    with tempfile.TemporaryDirectory(prefix="cfcmt_lq_collect_") as tmp_dir:
        _start_sumo(sumo_api, Path(task["sumocfg"]), seed, tripinfo_output=Path(tmp_dir) / "trip.xml")
        try:
            infos = _tls_phase_infos(sumo_api)
            up_nb, down_nb, _ = build_1hop_tls_neighbors(infos)
            executors = build_safe_phase_executors(sumo_api, infos)
            observer = PartialCvObserver(sumo_api=sumo_api, infos=infos, seed=seed, p_cv=p_cv)
            observer.observe_step(sumo_api, dt_sec=1.0)
            begin_t = float(sumo_api.simulation.getTime())
            end_t = begin_t + DURATION_SEC

            while float(sumo_api.simulation.getTime()) < end_t:
                now_t = float(sumo_api.simulation.getTime())
                elapsed = now_t - begin_t
                if WARMUP_SEC - 1e-9 <= elapsed < DURATION_SEC - 1e-9:
                    b = extract_lane_mechanism_features(infos=infos, observer=observer, up_nb=up_nb, down_nb=down_nb)
                    y_map, _, _, _ = _query_ground_truth_lane_arrays(sumo_api, b.lane_ids, observer.in_to_out_lanes)
                    n_l = len(b.lane_ids)
                    rec["X_halted"].append(b.X_halted.astype(np.float32))
                    rec["X_moving"].append(b.X_moving.astype(np.float32))
                    rec["X_down_occ"].append(b.X_down_occ.astype(np.float32))
                    rec["X_dense"].append(b.X_dense.astype(np.float32))
                    for m in ("halted", "moving", "down_occ"):
                        rec[f"anchor_{m}"].append(b.anchors[m].astype(np.float32))
                        rec[f"lb_{m}"].append(b.lower_bounds[m].astype(np.float32))
                        rec[f"ub_{m}"].append(b.upper_bounds[m].astype(np.float32))
                        rec[f"y_{m}"].append(y_map[m].astype(np.float32))
                    rec["y_q_eff"].append(y_map["q_eff"].astype(np.float32))
                    rec["lane_lengths"].append(b.lane_lengths.astype(np.float32))
                    rec["epoch_sec"].append(np.full(n_l, elapsed, dtype=np.float32))
                    rec["seed_ids"].append(np.full(n_l, seed, dtype=np.int32))
                    rec["scenario_ids"].append(np.full(n_l, scenario))
                    rec["domain_ids"].append(np.full(n_l, domain))
                    if CONS_GP_ESTIMATES_KEY in rec:
                        # The mean of per-exit capped occupancies requires the live observer.
                        cons_gp = _prediction_arrays(compute_physics_baseline_estimates(b, observer))
                        rec[CONS_GP_ESTIMATES_KEY].append(np.column_stack([cons_gp[k] for k in OFFLINE_ESTIMATE_KEYS]))

                mode = "conservation_gp" if rng.random() < 0.80 else "shockwave_gp"
                for tls_id in sorted(infos):
                    act = select_observed_pressure_phase(info=infos[tls_id], executor=executors[tls_id], observer=observer, mode=mode)
                    executors[tls_id].request(act)

                steps = min(CONTROL_INTERVAL_SEC, max(int(math.ceil(end_t - now_t)), 0))
                for _ in range(steps):
                    t0 = float(sumo_api.simulation.getTime())
                    sumo_api.simulation.step()
                    dt = max(float(sumo_api.simulation.getTime()) - t0, 0.0)
                    for ex in executors.values():
                        ex.advance(dt)
                    observer.observe_step(sumo_api, dt_sec=max(dt, 1.0))
        finally:
            try:
                sumo_api.close()
            except Exception:
                pass

    merged = {k: np.concatenate(v, axis=0) for k, v in rec.items()}
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **merged)
    return {"scenario": scenario, "domain": domain, "seed": seed, "n_rows": int(merged["y_halted"].shape[0]), "state_restores": 0}


def eval_closed_loop_cell_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single closed-loop `(scenario, seed, policy)` cell with safe phase executors."""
    from cf_h2o.sumo_runtime import load_libsumo
    from cf_h2o.eval.traffic_signal_resco_cfcmt_benchmark import _parse_tripinfo_metrics
    from cf_h2o.eval.traffic_signal_resco_phase_benchmark import (
        _controlled_lane_set,
        _start_sumo,
        _tls_phase_infos,
    )
    from cf_h2o.eval.traffic_signal_resco_cfcmt_v3 import _collision_incident_key
    from cf_h2o.traffic_signal.safe_phase_controller import (
        aggregate_phase_audits,
        build_safe_phase_executors,
    )
    from experiments.tsc_partial_cv_pilot_20261118.cfcmt_cv_model import build_1hop_tls_neighbors
    from experiments.tsc_partial_cv_pilot_20261118.cv_sensor import PartialCvObserver

    policy, seed, p_cv = str(task["policy"]), int(task["seed"]), float(task["p_cv"])
    cfg = AnalyticalPressureConfig(**task["pressure_cfg"])
    model = None
    if task.get("model_path"):
        model_bytes = Path(task["model_path"]).read_bytes()
        expected_sha256 = task.get("model_file_sha256")
        if expected_sha256 is not None and hashlib.sha256(model_bytes).hexdigest() != expected_sha256:
            raise ValueError(f"Model file changed during evaluation setup: {task['model_path']}")
        model = pickle.loads(model_bytes)
        del model_bytes

    sumo_api = load_libsumo()
    with tempfile.TemporaryDirectory(prefix="cfcmt_lq_eval_") as tmp_dir:
        tripinfo = Path(tmp_dir) / "tripinfo.xml"
        _start_sumo(sumo_api, Path(task["sumocfg"]), seed, tripinfo_output=tripinfo)
        departed = arrived = starting_teleports = spill_steps = total_steps = 0
        active_c: list[float] = []
        pending_c: list[float] = []
        col_keys: set[tuple[str, str, str, str]] = set()
        try:
            infos = _tls_phase_infos(sumo_api)
            lanes = _controlled_lane_set(infos)
            up_nb, down_nb, _ = build_1hop_tls_neighbors(infos)
            executors = build_safe_phase_executors(sumo_api, infos)
            observer = PartialCvObserver(sumo_api=sumo_api, infos=infos, seed=seed, p_cv=1.0 if policy.startswith("oracle_") else p_cv)
            observer.observe_step(sumo_api, dt_sec=1.0)
            begin_t = float(sumo_api.simulation.getTime())
            end_t = begin_t + DURATION_SEC

            while float(sumo_api.simulation.getTime()) < end_t:
                now_t = float(sumo_api.simulation.getTime())
                oracle = policy.startswith("oracle_")
                if oracle:
                    _, lane_q, out_occ_pct_cache, out_q_cache = _query_ground_truth_lane_arrays(sumo_api, observer.incoming_lanes, observer.in_to_out_lanes)
                    lane_docc = {k: v / 100.0 for k, v in out_occ_pct_cache.items()} if cfg.law == "exact_gp" else out_occ_pct_cache
                    lane_dq = out_q_cache
                else:
                    b = extract_lane_mechanism_features(infos=infos, observer=observer, up_nb=up_nb, down_nb=down_nb)
                    pred = compute_physics_baseline_estimates(b, observer) if model is None else model.predict(b)
                    lane_q, lane_docc = pred.to_q_eff_map(), pred.to_down_occ_map()
                    lane_dq = _compute_partial_cv_down_q(
                        b.lane_ids,
                        lane_q,
                        observer,
                        lane_down_occ=lane_docc if model is not None else None,
                    )
                for tls_id in sorted(infos):
                    act = select_phase_from_lane_estimates(
                        info=infos[tls_id], executor=executors[tls_id], observer=observer,
                        lane_q_eff=lane_q, lane_down_occ=lane_docc, lane_down_q=lane_dq, config=cfg,
                        downstream_by_out_lane=oracle,
                    )
                    executors[tls_id].request(act)
                steps = min(CONTROL_INTERVAL_SEC, max(int(math.ceil(end_t - now_t)), 0))
                for _ in range(steps):
                    t0 = float(sumo_api.simulation.getTime())
                    sumo_api.simulation.step()
                    t1 = float(sumo_api.simulation.getTime())
                    dt = max(t1 - t0, 0.0)
                    for ex in executors.values():
                        ex.advance(dt)
                    observer.observe_step(sumo_api, dt_sec=max(dt, 1.0))
                    departed += int(sumo_api.simulation.getDepartedNumber())
                    arrived += int(sumo_api.simulation.getArrivedNumber())
                    starting_teleports += int(sumo_api.simulation.getStartingTeleportNumber())
                    col_keys.update(_collision_incident_key(c) for c in sumo_api.simulation.getCollisions())
                    if t1 >= begin_t + WARMUP_SEC:
                        active_c.append(float(sumo_api.vehicle.getIDCount()))
                        pending_c.append(float(len(sumo_api.simulation.getPendingVehicles())))
                        for l in lanes:
                            total_steps += 1
                            if 100.0 * float(sumo_api.lane.getLastStepOccupancy(l)) >= 40.0:
                                spill_steps += 1
            demand_pop = departed + int(len(sumo_api.simulation.getPendingVehicles()))
            audit = aggregate_phase_audits(executors)
        finally:
            try:
                sumo_api.close()
            except Exception:
                pass
        trip = _parse_tripinfo_metrics(tripinfo)

    return {
        "family": str(task["family"]), "scenario": str(task["scenario"]), "seed": seed, "policy": policy,
        "mean_waiting_sec": round(float(trip["mean_tripinfo_waiting_time"]), 4),
        "system_vehicle_hours": round(float(sum(a + p for a, p in zip(active_c, pending_c))) / 3600.0, 4),
        "completion_ratio": round(float(arrived / max(demand_pop, 1)), 4),
        "switch_count": int(audit.get("switches", 0)),
        "spillback_occ40_frac": round(float(spill_steps / max(total_steps, 1)), 5),
        "collision_incidents": int(len(col_keys)), "starting_teleports": int(starting_teleports),
    }


def _result_dir_byte_cap(result_dir: Path, *, eval_split: str = "dev") -> int:
    if eval_split == "virgin":
        return MAX_RESULT_DIR_BYTES_EXPANDED
    existing = result_dir / "closed_loop_summary.json"
    if existing.is_file():
        try:
            head = existing.read_text(encoding="utf-8")[:512]
            if '"eval_split":"virgin"' in head or '"eval_split": "virgin"' in head:
                return MAX_RESULT_DIR_BYTES_EXPANDED
        except OSError:
            pass
    return MAX_RESULT_DIR_BYTES_DEFAULT


def _run_collection_stage(
    *, stage: str, tasks: list[dict[str, Any]], merge_groups: Mapping[str, list[Path]],
    result_dir: Path, workers: int, enable_resume: bool, manifest_meta: Mapping[str, Any],
    worker_fn: Any = collect_passive_rollout_worker,
    eval_split: str = "dev",
) -> dict[str, Any]:
    array_keys = NPZ_ARRAY_KEYS + (CONS_GP_ESTIMATES_KEY,) if stage == "collect_target_adapt" else NPZ_ARRAY_KEYS
    pending, rows = [], []
    for t in tasks:
        p = Path(t["out_npz"])
        if enable_resume and p.is_file():
            with np.load(p, allow_pickle=False) as d:
                if all(k in d.files for k in array_keys):
                    widths_ok = all(
                        d[k].ndim == 2 and int(d[k].shape[1]) == w
                        for k, w in EXPECTED_FEATURE_WIDTHS.items()
                    )
                    raw_s = np.asarray(d["seed_ids"], dtype=np.float64)
                    seeds_ok = (
                        raw_s.size > 0
                        and bool(np.all(np.isfinite(raw_s)))
                        and bool(np.all(raw_s == np.floor(raw_s)))
                        and {int(s) for s in np.unique(raw_s)} == {int(t["seed"])}
                    )
                    if widths_ok and seeds_ok:
                        rows.append({"scenario": t["scenario"], "domain": t["domain"], "seed": t["seed"], "n_rows": int(d["y_halted"].shape[0]), "state_restores": 0})
                        continue
        pending.append(t)
    total, done = len(tasks), len(rows)
    print(f"SCHEDULEURM_PROGRESS stage={stage} done={done}/{total} pct={100.0 * done / max(total, 1):.1f}", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = [pool.submit(worker_fn, t) for t in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                rows.append(rec)
                done += 1
                print(f"SCHEDULEURM_PROGRESS stage={stage} done={done}/{total} pct={100.0 * done / max(total, 1):.1f} cell={rec['scenario']}:s{rec['seed']}", flush=True)
    merged_counts = {lbl: _concat_npz_files(paths, Path(lbl), array_keys) for lbl, paths in merge_groups.items()}
    manifest = {**manifest_meta, "stage": stage, "state_restores": 0, "total_rollouts": len(rows), "total_rows": sum(r["n_rows"] for r in rows), "merged_dataset_rows": merged_counts, "rollouts": sorted(rows, key=lambda x: (str(x["scenario"]), int(x["seed"])))}
    (result_dir / f"{stage}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit_result_dir_hygiene(result_dir, max_total_bytes=_result_dir_byte_cap(result_dir, eval_split=eval_split))
    return manifest


def run_fit_models(*, data_dir: Path, result_dir: Path, p_cv: float = 0.10, adapt_draw_index: int = -1, random_state: int = 42, eval_split: str = "dev") -> dict[str, Any]:
    """Train zero-shot, few-shot (15m/30m/60m), and matched baselines; save `.pkl` strictly in `--data-dir`."""
    d_dir, r_dir = validate_data_and_result_dirs(data_dir, result_dir)
    ptag = _p_tag(p_cv)
    ds_dir = d_dir / "datasets"
    m_dir = d_dir / "models" / f"{ptag}_d{adapt_draw_index}"
    m_dir.mkdir(parents=True, exist_ok=True)

    with np.load(ds_dir / f"source_passive_{ptag}.npz", allow_pickle=False) as s_npz:
        src_ds = {k: s_npz[k] for k in s_npz.files}
    _validate_dataset_schema(src_ds, context="source_passive", expected_seeds=SOURCE_SEEDS)

    expected_adapt_seeds = resolve_adaptation_seeds(adapt_draw_index)
    for fam in TARGET_FAMILIES:
        t_check = ds_dir / f"target_adapt_{fam}_{ptag}_d{adapt_draw_index}.npz"
        if not t_check.is_file():
            raise FileNotFoundError(
                f"Missing required target adaptation dataset for family {fam!r}: {t_check}. "
                "Refusing to write partial models or leave stale few-shot models in place."
            )

    cfcmt_b0 = FactoredLatentQueueEstimator().fit(src_ds, random_state=random_state)
    dense_b0 = DenseH2OLatentQueueEstimator().fit(src_ds, random_state=random_state)
    deconf_dense_b0 = DeconfoundedDenseH2OLatentQueueEstimator().fit(src_ds, random_state=random_state)
    placebo_b0 = SourcePlaceboLatentQueueEstimator().fit(src_ds, random_state=random_state)

    for name, obj in (
        ("cfcmt_lq_b0", cfcmt_b0),
        ("dense_h2o_lq_b0", dense_b0),
        ("deconf_dense_h2o_lq_b0", deconf_dense_b0),
        ("source_placebo_lq_b0", placebo_b0),
    ):
        with open(m_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(obj, fh)

    expected_adapt_seeds = resolve_adaptation_seeds(adapt_draw_index)
    by_family: dict[str, dict[str, Any]] = {}
    adapt_diagnostics: dict[str, dict[str, Any]] = {}
    for fam in TARGET_FAMILIES:
        t_path = ds_dir / f"target_adapt_{fam}_{ptag}_d{adapt_draw_index}.npz"
        if not t_path.is_file():
            raise FileNotFoundError(
                f"Missing required target adaptation dataset for family {fam!r}: {t_path}. "
                "Refusing to skip family or leave stale few-shot models in place."
            )
        with np.load(t_path, allow_pickle=False) as t_npz:
            t_full = {k: t_npz[k] for k in t_npz.files}
        _validate_dataset_schema(
            t_full,
            context=f"target_adapt_{fam}_d{adapt_draw_index}",
            expected_seeds=expected_adapt_seeds,
        )
        epochs = np.asarray(t_full["epoch_sec"], dtype=np.float64)
        eval_mask = epochs >= WARMUP_SEC + 1800.0
        eval_epochs = epochs[eval_mask]
        if np.unique(t_full["seed_ids"]).size < 2:
            raise ValueError(f"{fam}: few-shot adaptation requires at least two distinct seeds for seed-grouped OOF CV.")
        if not eval_epochs.size:
            raise ValueError(f"{fam}: no offline holdout rows at or after {WARMUP_SEC + 1800.0:g} seconds.")
        if CONS_GP_ESTIMATES_KEY not in t_full:
            raise ValueError(f"{t_path} lacks exact Cons-GP estimates. Rerun collect_target_adapt to refresh the rollout data.")
        t_eval = {k: v[eval_mask] for k, v in t_full.items()}
        eval_bundle = _dataset_to_bundle(t_eval)
        anc_q = reconstruct_effective_lane_demand(eval_bundle.anchors["halted"], eval_bundle.anchors["moving"], eval_bundle.lane_lengths)
        cons_gp = dict(zip(OFFLINE_ESTIMATE_KEYS, t_eval[CONS_GP_ESTIMATES_KEY].T, strict=True))

        fam_audit: dict[str, Any] = {
            "physics_anchor": _offline_error_metrics({**eval_bundle.anchors, "q_eff": anc_q}, t_eval),
            "cons_gp_estimator": _offline_error_metrics(cons_gp, t_eval),
        }
        fam_adapt: dict[str, Any] = {}
        for mname, mobj in (
            ("cfcmt_lq_b0", cfcmt_b0),
            ("dense_h2o_lq_b0", dense_b0),
            ("deconf_dense_h2o_lq_b0", deconf_dense_b0),
            ("source_placebo_lq_b0", placebo_b0),
        ):
            fam_audit[mname] = _offline_error_metrics(_prediction_arrays(mobj.predict(eval_bundle)), t_eval)

        for bmin in FEW_SHOT_BUDGETS_MIN:
            t_slice = slice_dataset_by_budget_minutes(t_full, bmin)
            group_ids = t_slice["seed_ids"]
            if np.unique(group_ids).size < 2:
                raise ValueError(f"{fam}: the {bmin}-minute budget requires at least two distinct seeds for seed-grouped OOF CV.")
            train_epochs = t_slice["epoch_sec"]
            if train_epochs.size and not train_epochs.max() < eval_epochs.min():
                raise ValueError(f"{fam}: the {bmin}-minute training epochs overlap the offline holdout.")
            adapted = copy.deepcopy(cfcmt_b0)
            fam_adapt[f"fs{bmin}m"] = adapted.adapt_few_shot(t_slice, group_ids=group_ids)
            with open(m_dir / f"cfcmt_lq_fs{bmin}m_{fam}.pkl", "wb") as fh:
                pickle.dump(adapted, fh)
            fam_audit[f"cfcmt_lq_fs{bmin}m"] = _offline_error_metrics(_prediction_arrays(adapted.predict(eval_bundle)), t_eval)

        t_slice_30 = slice_dataset_by_budget_minutes(t_full, 30)
        to_model = TargetOnlyLatentQueueEstimator().fit(t_slice_30, random_state=random_state)
        with open(m_dir / f"target_only_lq_fs30m_{fam}.pkl", "wb") as fh:
            pickle.dump(to_model, fh)
        fam_audit["target_only_lq_fs30m"] = _offline_error_metrics(_prediction_arrays(to_model.predict(eval_bundle)), t_eval)

        by_family[fam] = fam_audit
        adapt_diagnostics[fam] = fam_adapt
        print(f"SCHEDULEURM_PROGRESS stage=fit_models family={fam} status=done", flush=True)

    summary = {"stage": "fit_models", "p_cv": float(p_cv), "adapt_draw_index": int(adapt_draw_index), "source_rows": int(src_ds["y_halted"].shape[0]), "by_family": by_family, "adapt_diagnostics": adapt_diagnostics}
    (r_dir / "offline_model_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    audit_result_dir_hygiene(r_dir, max_total_bytes=_result_dir_byte_cap(r_dir, eval_split=eval_split))
    return summary


def _policy_spec(policy: str, family: str, models_dir: Path, sagp_cfg: AnalyticalPressureConfig) -> tuple[AnalyticalPressureConfig, Path | None]:
    gp_cfg = AnalyticalPressureConfig(law="exact_gp", down_occ_weight=0.02, use_maxred=False)
    mp_cfg = AnalyticalPressureConfig(law="max_pressure", down_occ_weight=0.0, down_queue_weight=1.0, use_maxred=False)
    maxred_cfg = AnalyticalPressureConfig(law="exact_gp", down_occ_weight=0.02, use_maxred=True)
    if policy == "maxred_cons_gp":
        cfg = maxred_cfg
    elif policy.endswith("_sagp"):
        cfg = sagp_cfg
    elif policy.endswith("_mp"):
        cfg = mp_cfg
    else:
        cfg = gp_cfg
    mapping = {
        "cfcmt_lq_b0_gp": "cfcmt_lq_b0.pkl", "cfcmt_lq_b0_mp": "cfcmt_lq_b0.pkl", "cfcmt_lq_b0_sagp": "cfcmt_lq_b0.pkl",
        "cfcmt_lq_fs30m_gp": f"cfcmt_lq_fs30m_{family}.pkl", "cfcmt_lq_fs30m_mp": f"cfcmt_lq_fs30m_{family}.pkl", "cfcmt_lq_fs30m_sagp": f"cfcmt_lq_fs30m_{family}.pkl",
        "cfcmt_lq_fs60m_mp": f"cfcmt_lq_fs60m_{family}.pkl", "cfcmt_lq_fs60m_sagp": f"cfcmt_lq_fs60m_{family}.pkl",
        "dense_h2o_lq_b0_mp": "dense_h2o_lq_b0.pkl", "dense_h2o_lq_b0_sagp": "dense_h2o_lq_b0.pkl",
        "deconf_dense_h2o_lq_b0_mp": "deconf_dense_h2o_lq_b0.pkl", "deconf_dense_h2o_lq_b0_sagp": "deconf_dense_h2o_lq_b0.pkl",
        "target_only_lq_fs30m_mp": f"target_only_lq_fs30m_{family}.pkl", "target_only_lq_fs30m_sagp": f"target_only_lq_fs30m_{family}.pkl",
        "source_placebo_lq_b0_mp": "source_placebo_lq_b0.pkl", "source_placebo_lq_b0_sagp": "source_placebo_lq_b0.pkl",
    }
    mp = models_dir / mapping[policy] if policy in mapping else None
    return cfg, mp


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_eval_checkpoint(path: Path, metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(saved, dict) or saved.get("metadata") != metadata:
        return None
    row = saved.get("row")
    if isinstance(row, dict) and all(row.get(k) == metadata[k] for k in ("family", "scenario", "seed", "policy")):
        return row
    return None


def _load_frozen_rl_rows(
    path: Path,
    *,
    eval_cells: set[tuple[str, int]],
    p_cv: float,
    require_complete_cells: set[tuple[str, int]] | None = None,
) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw["rows"] if isinstance(raw, dict) else raw
    seen: set[tuple[str, int, str]] = set()
    matched = []
    for row in rows:
        policy = str(row["policy"])
        if policy not in FROZEN_RL_POLICIES:
            continue
        if "p_cv" not in row:
            raise ValueError(f"Frozen RL row missing explicit p_cv in {path}: {row}")
        row_p_cv = float(row["p_cv"])
        if not math.isfinite(row_p_cv):
            raise ValueError(f"Frozen RL row has non-finite p_cv in {path}: {row}")
        if abs(row_p_cv - float(p_cv)) > 1e-9:
            continue
        scenario, seed = str(row["scenario"]), int(row["seed"])
        if (scenario, seed) not in eval_cells:
            continue
        key = (scenario, seed, policy)
        if key in seen:
            raise ValueError(f"Duplicate frozen RL cell {key} in {path}")
        seen.add(key)
        matched.append({
            "family": SCENARIO_TO_TARGET_FAMILY[scenario], "scenario": scenario, "seed": seed, "policy": policy,
            "mean_waiting_sec": float(row["mean_waiting_sec"]), "system_vehicle_hours": float(row["system_vehicle_hours"]),
            **{k: row[k] for k in ("completion_ratio", "switch_count", "spillback_occ40_frac", "collision_incidents", "starting_teleports") if k in row},
        })
    if require_complete_cells is not None:
        if not require_complete_cells:
            raise ValueError(f"Frozen RL completeness check requires non-empty benchmark cells for {path}")
        ep16_cells = {(r["scenario"], int(r["seed"])) for r in matched if r["policy"] == "mplight_cv_ep16"}
        missing = sorted(require_complete_cells - ep16_cells)
        if missing:
            raise ValueError(
                f"Frozen RL archive {path} missing {len(missing)} required benchmark cells for mplight_cv_ep16 at p_cv={p_cv}: {missing[:5]}"
            )
    return matched


def _detect_runtime_sumo_version() -> str:
    """Verify libsumo runtime and version pin fail-closed (never swallow version mismatches)."""
    from cf_h2o.sumo_runtime import libsumo_version, load_libsumo

    return libsumo_version(load_libsumo())


def _validate_confirmation_contract(
    *,
    confirmation_mode: str,
    eval_split: str,
    p_cv: float,
    adapt_draw_index: int,
    expanded_virgin_count: int,
    control_law_json: Path | None,
    sagp_cfg: AnalyticalPressureConfig,
    frozen_rl_json: Path | None,
    policies: Sequence[str] = CLOSED_LOOP_POLICIES,
    runtime_sumo_ver: str | None = None,
) -> None:
    if confirmation_mode == "none":
        return
    if eval_split != "virgin":
        raise ValueError(f"--confirmation-mode={confirmation_mode!r} requires --eval-split=virgin.")
    if control_law_json is None:
        raise ValueError(f"--confirmation-mode={confirmation_mode!r} requires an explicit --control-law-json.")
    if confirmation_mode == "main_20seed":
        if int(expanded_virgin_count) != 20:
            raise ValueError(f"main_20seed requires expanded_virgin_count=20, got {expanded_virgin_count}")
        if abs(float(p_cv) - 0.10) > 1e-9:
            raise ValueError(f"main_20seed requires p_cv=0.10, got {p_cv}")
        if int(adapt_draw_index) != -1:
            raise ValueError(f"main_20seed requires adapt_draw_index=-1, got {adapt_draw_index}")
        if set(policies) != set(CLOSED_LOOP_POLICIES):
            raise ValueError(f"main_20seed requires all {len(CLOSED_LOOP_POLICIES)} policies for exact Holm families.")
        if sagp_cfg != UNIVERSAL_LAW_SPECS["sagp_strong"]:
            raise ValueError(
                f"main_20seed requires exact frozen Stage-0 sagp_strong {UNIVERSAL_LAW_SPECS['sagp_strong']}, got {sagp_cfg}"
            )
        if runtime_sumo_ver is not None and runtime_sumo_ver != "mock_worker" and runtime_sumo_ver != "1.22.0":
            raise ValueError(f"main_20seed requires exact SUMO 1.22.0 parity, got {runtime_sumo_ver!r}")
        if frozen_rl_json is None:
            raise ValueError("main_20seed requires --frozen-rl-json for exact 60/60 ep16 pairing.")
    elif confirmation_mode == "exp_c_draw":
        if int(adapt_draw_index) not in (0, 1, 2):
            raise ValueError(f"exp_c_draw requires adapt_draw_index in {{0, 1, 2}}, got {adapt_draw_index}")
        if int(expanded_virgin_count) not in (0, 10):
            raise ValueError(f"exp_c_draw requires 10-seed benchmark panel (expanded_virgin_count in {{0, 10}}), got {expanded_virgin_count}")
        if abs(float(p_cv) - 0.10) > 1e-9:
            raise ValueError(f"exp_c_draw requires p_cv=0.10, got {p_cv}")
    elif confirmation_mode == "exp_d_penetration":
        if int(expanded_virgin_count) not in (0, 10):
            raise ValueError(f"exp_d_penetration requires 10-seed benchmark panel, got {expanded_virgin_count}")
        if not any(abs(float(p_cv) - x) <= 1e-9 for x in (0.05, 0.10, 0.20, 0.50, 1.00)):
            raise ValueError(f"exp_d_penetration requires p_cv in {{0.05, 0.10, 0.20, 0.50, 1.00}}, got {p_cv}")
    else:
        raise ValueError(f"Unknown confirmation_mode: {confirmation_mode!r}")


def run_eval_closed_loop(
    *, data_dir: Path, result_dir: Path, staged_scenarios_dir: Path, ext_targets_dir: Path,
    eval_split: str = "dev", p_cv: float = 0.10, workers: int = 12,
    control_law_json: Path | None = None, enable_resume: bool = True,
    adapt_draw_index: int = -1, expanded_virgin_count: int = 0,
    frozen_rl_json: Path | None = None,
    confirmation_mode: str = "none",
    policies: Sequence[str] = CLOSED_LOOP_POLICIES,
    worker_fn: Any = eval_closed_loop_cell_worker,
) -> dict[str, Any]:
    """Run closed-loop target evaluation and write compact summary + `version_report.md`."""
    eval_split = str(eval_split).strip().lower()
    d_dir, r_dir = validate_data_and_result_dirs(data_dir, result_dir)
    if eval_split == "virgin" and control_law_json is None:
        raise ValueError(
            "Virgin confirmation unconditionally requires an explicit validated --control-law-json from Stage-0."
        )
    sagp_cfg = load_control_law_config(control_law_json)
    runtime_sumo_ver = (
        _detect_runtime_sumo_version()
        if worker_fn is eval_closed_loop_cell_worker
        else "mock_worker"
    )
    _validate_confirmation_contract(
        confirmation_mode=confirmation_mode,
        eval_split=eval_split,
        p_cv=p_cv,
        adapt_draw_index=adapt_draw_index,
        expanded_virgin_count=expanded_virgin_count,
        control_law_json=control_law_json,
        sagp_cfg=sagp_cfg,
        frozen_rl_json=frozen_rl_json,
        policies=policies,
        runtime_sumo_ver=runtime_sumo_ver,
    )
    ptag = _p_tag(p_cv)
    m_dir = d_dir / "models" / f"{ptag}_d{adapt_draw_index}"
    ckpt_dir = d_dir / f"eval_ckpts_{eval_split}_{ptag}_d{adapt_draw_index}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_scens = resolve_target_scenarios(staged_scenarios_dir=staged_scenarios_dir, ext_targets_dir=ext_targets_dir, must_exist=True)

    tasks: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    model_hashes: dict[Path, str] = {}
    sumocfg_hashes: dict[Path, str] = {}
    eval_cells: set[tuple[str, int]] = set()
    for scen, cfg_path in target_scens.items():
        fam = SCENARIO_TO_TARGET_FAMILY[scen]
        seeds = target_eval_seeds_for_split(fam, eval_split, expanded_virgin_count=expanded_virgin_count)
        eval_cells.update((scen, seed) for seed in seeds)
        if cfg_path not in sumocfg_hashes:
            sumocfg_hashes[cfg_path] = _sha256_file(cfg_path) if cfg_path.is_file() else "missing"
        for pol in policies:
            pcfg, mpath = _policy_spec(pol, fam, m_dir, sagp_cfg)
            if mpath is not None and mpath not in model_hashes:
                model_hashes[mpath] = _sha256_file(mpath)
            config = {
                "policy": pol, "p_cv": float(p_cv), "pressure_cfg": asdict(pcfg),
                "model_file_sha256": model_hashes[mpath] if mpath is not None else None,
                "sumo_version": runtime_sumo_ver,
                "sumocfg_sha256": sumocfg_hashes[cfg_path],
            }
            config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
            fingerprint = hashlib.sha256(config_bytes).hexdigest()[:12]
            for seed in seeds:
                metadata = {**config, "family": fam, "scenario": scen, "seed": seed, "sumocfg": str(cfg_path)}
                task = {**metadata, "model_path": str(mpath) if mpath is not None else None}
                tasks.append((ckpt_dir / f"{scen}_s{seed}_{pol}_{fingerprint}.json", metadata, task))

    frozen_rows = []
    if frozen_rl_json is not None and eval_split == "virgin":
        bench_cells = {
            (scen, seed)
            for scen in target_scens
            for seed in (
                VIRGIN_SALTLAKE_SEEDS
                if SCENARIO_TO_TARGET_FAMILY[scen] == "saltlake"
                else VIRGIN_LA_JINAN_SEEDS
            )
            if (scen, seed) in eval_cells
        }
        if confirmation_mode == "main_20seed" and len(bench_cells) != 60:
            raise ValueError(f"main_20seed requires exact 60 benchmark cells, got {len(bench_cells)}")
        frozen_rows = _load_frozen_rl_rows(
            frozen_rl_json,
            eval_cells=bench_cells,
            p_cv=p_cv,
            require_complete_cells=bench_cells if (confirmation_mode == "main_20seed" or len(bench_cells) == 60) else None,
        )

    completed, pending = [], []
    for ckpt, metadata, task in tasks:
        row = _load_eval_checkpoint(ckpt, metadata) if enable_resume else None
        if row is not None:
            completed.append(row)
        else:
            pending.append((ckpt, metadata, task))
    total, done = len(tasks), len(completed)
    print(f"SCHEDULEURM_PROGRESS stage=eval_closed_loop done={done}/{total} pct={100.0 * done / max(total, 1):.1f}", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
            fmap = {pool.submit(worker_fn, task): (ckpt, metadata) for ckpt, metadata, task in pending}
            for fut in as_completed(fmap):
                row = fut.result()
                for metric_k in ("mean_waiting_sec", "system_vehicle_hours", "completion_ratio"):
                    val = float(row.get(metric_k, float("nan")))
                    if not math.isfinite(val):
                        raise ValueError(f"Refusing to checkpoint non-finite {metric_k}={val!r} for {row}")
                ckpt, metadata = fmap[fut]
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ckpt_dir, suffix=".tmp", delete=False) as fh:
                    temp_path = Path(fh.name)
                    try:
                        json.dump({"metadata": metadata, "row": row}, fh)
                        fh.close()
                        temp_path.replace(ckpt)
                    finally:
                        temp_path.unlink(missing_ok=True)
                completed.append(row)
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"SCHEDULEURM_PROGRESS stage=eval_closed_loop done={done}/{total} pct={100.0 * done / max(total, 1):.1f} cell={row['scenario']}:{row['policy']}:s{row['seed']}", flush=True)

    completed.extend(frozen_rows)
    tables = build_city_summary_tables(completed)
    baselines_mp = (
        "cons_gp", "maxred_cons_gp", "cons_mp", "cons_sagp",
        "dense_h2o_lq_b0_mp", "deconf_dense_h2o_lq_b0_mp",
        "target_only_lq_fs30m_mp", "source_placebo_lq_b0_mp",
    )
    baselines_sagp = (
        "cons_gp", "maxred_cons_gp", "cons_mp", "cons_sagp",
        "dense_h2o_lq_b0_sagp", "deconf_dense_h2o_lq_b0_sagp",
        "target_only_lq_fs30m_sagp", "source_placebo_lq_b0_sagp",
    )
    # Keep paired_audits on homogeneous comparator sets; frozen 10-seed ep16 is audited
    # strictly in its pre-registered 2-comparison Family 2 inside pre_registered_families.
    paired = {
        cand: paired_three_city_audit(
            completed,
            candidate_policy=cand,
            comparator_policies=baselines_mp if cand.endswith("_mp") else baselines_sagp,
        )
        for cand in (
            "cfcmt_lq_b0_gp",
            "cfcmt_lq_b0_mp",
            "cfcmt_lq_b0_sagp",
            "cfcmt_lq_fs30m_gp",
            "cfcmt_lq_fs30m_mp",
            "cfcmt_lq_fs30m_sagp",
            "cfcmt_lq_fs60m_mp",
            "cfcmt_lq_fs60m_sagp",
        )
        if cand in tables["policies"]
    }
    pre_registered_families = build_pre_registered_confirmation_audits(completed)
    offline_path = r_dir / "offline_model_audit.json"
    offline_audit = json.loads(offline_path.read_text(encoding="utf-8")) if offline_path.is_file() else None
    sorted_rows = sorted(completed, key=lambda r: (str(r["scenario"]), int(r["seed"]), str(r["policy"])))
    summary = {
        "stage": "eval_closed_loop",
        "confirmation_mode": confirmation_mode,
        "eval_split": eval_split,
        "p_cv": float(p_cv),
        "adapt_draw_index": int(adapt_draw_index),
        "expanded_virgin_count": int(expanded_virgin_count),
        "sumo_version": runtime_sumo_ver,
        "universal_sagp_config": asdict(sagp_cfg),
        "city_tables": tables,
        "pre_registered_families": pre_registered_families,
        "paired_audits": paired,
        "cell_count": len(completed),
        "rows": sorted_rows,
    }
    if len(completed) > 400:
        (r_dir / "closed_loop_summary.json").write_text(
            json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    else:
        (r_dir / "closed_loop_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    report_md = render_version_report_md(
        title=f"Route-A CFCMT-LQ Evaluation Report ({eval_split})",
        metadata={
            "confirmation_mode": confirmation_mode,
            "eval_split": eval_split,
            "p_cv": p_cv,
            "adapt_draw_index": adapt_draw_index,
            "expanded_virgin_count": expanded_virgin_count,
            "sumo_version": runtime_sumo_ver,
            "sagp_law": sagp_cfg.law,
            "cells": len(completed),
        },
        city_tables=tables,
        pre_registered_families=pre_registered_families,
        paired_audits=paired,
        offline_audit=offline_audit,
    )
    (r_dir / "version_report.md").write_text(report_md, encoding="utf-8")
    audit_result_dir_hygiene(r_dir, max_total_bytes=_result_dir_byte_cap(r_dir, eval_split=eval_split))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        required=True,
        choices=(
            "collect_source",
            "collect_target_adapt",
            "fit_models",
            "eval_closed_loop",
            "all_pilot",
            "summarize_exp_c",
            "summarize_exp_d",
        ),
    )
    p.add_argument("--data-dir", type=Path, default=DEFAULT_ROUTE_A_DATA_DIR)
    p.add_argument("--result-dir", type=Path, default=DEFAULT_ROUTE_A_RESULT_DIR)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--p-cv", type=float, default=0.10)
    p.add_argument("--eval-split", choices=("dev", "virgin"), default="dev")
    p.add_argument("--confirmation-mode", choices=("none", "main_20seed", "exp_c_draw", "exp_d_penetration"), default="none")
    p.add_argument("--policies", type=str, default="")
    p.add_argument("--control-law-json", type=Path, default=None)
    p.add_argument("--frozen-rl-json", type=Path, default=None)
    p.add_argument("--enable-resume", action="store_true")
    p.add_argument("--staged-scenarios-dir", type=Path, default=DEFAULT_STAGED_SCENARIOS_DIR)
    p.add_argument("--source-scenarios-dir", type=Path, default=DEFAULT_SOURCE_SCENARIOS_DIR)
    p.add_argument("--ext-targets-dir", type=Path, default=DEFAULT_EXT_TARGETS_DIR)
    p.add_argument("--adapt-draw-index", type=int, default=-1)
    p.add_argument("--expanded-virgin-count", type=int, default=0)
    p.add_argument("--exp-c-draw-jsons", type=str, default="")
    p.add_argument("--b0-summary-json", type=Path, default=None)
    p.add_argument("--exp-d-jsons", type=str, default="")
    return p


def _parse_policy_list(spec: str) -> tuple[str, ...]:
    if not spec.strip():
        return CLOSED_LOOP_POLICIES
    selected = tuple(p.strip() for p in spec.split(",") if p.strip())
    unknown = [p for p in selected if p not in CLOSED_LOOP_POLICIES]
    if unknown:
        raise ValueError(f"Unknown policy names in --policies: {unknown}")
    return selected


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.stage == "summarize_exp_c":
        r_dir = args.result_dir.resolve()
        r_dir.mkdir(parents=True, exist_ok=True)
        draw_map: dict[int, dict[str, Any]] = {}
        for item in (x.strip() for x in args.exp_c_draw_jsons.split(",") if x.strip()):
            d_str, p_str = item.split("=", 1)
            draw_map[int(d_str)] = json.loads(Path(p_str).read_text(encoding="utf-8"))
        b0_ref = json.loads(args.b0_summary_json.read_text(encoding="utf-8")) if args.b0_summary_json else None
        summ = summarize_experiment_c_draws(draw_map, b0_reference_summary=b0_ref)
        (r_dir / "experiment_c_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
        (r_dir / "experiment_c_report.md").write_text(render_experiment_c_report_md(summ), encoding="utf-8")
        audit_result_dir_hygiene(r_dir, max_total_bytes=MAX_RESULT_DIR_BYTES_EXPANDED)
        return
    if args.stage == "summarize_exp_d":
        r_dir = args.result_dir.resolve()
        r_dir.mkdir(parents=True, exist_ok=True)
        p_map: dict[float, dict[str, Any]] = {}
        for item in (x.strip() for x in args.exp_d_jsons.split(",") if x.strip()):
            p_str, path_str = item.split("=", 1)
            p_map[float(p_str)] = json.loads(Path(path_str).read_text(encoding="utf-8"))
        summ = summarize_experiment_d_penetration(p_map)
        (r_dir / "experiment_d_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
        (r_dir / "experiment_d_report.md").write_text(render_experiment_d_report_md(summ), encoding="utf-8")
        audit_result_dir_hygiene(r_dir, max_total_bytes=MAX_RESULT_DIR_BYTES_EXPANDED)
        return

    d_dir, r_dir = validate_data_and_result_dirs(args.data_dir, args.result_dir)
    ptag = _p_tag(args.p_cv)
    selected_policies = _parse_policy_list(args.policies)
    stages = ("collect_source", "collect_target_adapt", "fit_models", "eval_closed_loop") if args.stage == "all_pilot" else (args.stage,)

    for st in stages:
        if st == "collect_source":
            out_npz = d_dir / "datasets" / f"source_passive_{ptag}.npz"
            if args.stage == "all_pilot" and int(args.adapt_draw_index) >= 0 and out_npz.is_file():
                with np.load(out_npz, allow_pickle=False) as existing_src:
                    _validate_dataset_schema(existing_src, context="source_passive_reuse", expected_seeds=SOURCE_SEEDS)
                print(f"SCHEDULEURM_PROGRESS stage=collect_source status=reused_existing path={out_npz}", flush=True)
                continue
            scens = resolve_source_scenarios(staged_scenarios_dir=args.staged_scenarios_dir, source_scenarios_dir=args.source_scenarios_dir, must_exist=True)
            ckpt_dir = d_dir / f"collect_source_ckpts_{ptag}"
            tasks = [{"scenario": s, "domain": SOURCE_SCENARIO_DOMAINS[s], "sumocfg": str(c), "seed": sd, "p_cv": args.p_cv, "out_npz": str(ckpt_dir / f"{s}_s{sd}.npz")} for s, c in scens.items() for sd in SOURCE_SEEDS]
            _run_collection_stage(stage=st, tasks=tasks, merge_groups={str(out_npz): [Path(t["out_npz"]) for t in tasks]}, result_dir=r_dir, workers=args.workers, enable_resume=args.enable_resume, manifest_meta={"p_cv": args.p_cv, "seeds": list(SOURCE_SEEDS)}, eval_split=args.eval_split)
        elif st == "collect_target_adapt":
            scens = resolve_target_scenarios(staged_scenarios_dir=args.staged_scenarios_dir, ext_targets_dir=args.ext_targets_dir, must_exist=True)
            a_seeds = resolve_adaptation_seeds(args.adapt_draw_index)
            ckpt_dir = d_dir / f"collect_target_adapt_ckpts_{ptag}_d{args.adapt_draw_index}"
            tasks, groups = [], {}
            for s, c in scens.items():
                fam = SCENARIO_TO_TARGET_FAMILY[s]
                out_npz = str(d_dir / "datasets" / f"target_adapt_{fam}_{ptag}_d{args.adapt_draw_index}.npz")
                for sd in a_seeds:
                    p_out = ckpt_dir / f"{s}_s{sd}.npz"
                    tasks.append({"scenario": s, "domain": fam, "sumocfg": str(c), "seed": sd, "p_cv": args.p_cv, "out_npz": str(p_out), "record_cons_gp": True})
                    groups.setdefault(out_npz, []).append(p_out)
            _run_collection_stage(stage=st, tasks=tasks, merge_groups=groups, result_dir=r_dir, workers=args.workers, enable_resume=args.enable_resume, manifest_meta={"p_cv": args.p_cv, "adapt_draw_index": args.adapt_draw_index, "seeds": list(a_seeds)}, eval_split=args.eval_split)
        elif st == "fit_models":
            run_fit_models(data_dir=d_dir, result_dir=r_dir, p_cv=args.p_cv, adapt_draw_index=args.adapt_draw_index, eval_split=args.eval_split)
        elif st == "eval_closed_loop":
            run_eval_closed_loop(
                data_dir=d_dir, result_dir=r_dir, staged_scenarios_dir=args.staged_scenarios_dir,
                ext_targets_dir=args.ext_targets_dir, eval_split=args.eval_split, p_cv=args.p_cv,
                workers=args.workers, control_law_json=args.control_law_json, enable_resume=args.enable_resume,
                adapt_draw_index=args.adapt_draw_index, expanded_virgin_count=args.expanded_virgin_count,
                frozen_rl_json=args.frozen_rl_json, confirmation_mode=args.confirmation_mode,
                policies=selected_policies,
            )


if __name__ == "__main__":
    main()

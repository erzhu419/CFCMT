"""Stage-0 Dev-Only Diagnostic Suite for Route-A CFCMT-LQ (`DEV_SEEDS = (7077, 8087)` ONLY).

Executes two strictly pre-virgin diagnostic audits across all 6 target scenarios
(`la_1x4`, `jinan_3x4_real`, `jinan_3x4_real_2000`, `jinan_3x4_real_2500`,
`saltlake_400s_peak`, `saltlake_state_peak`):

- Part A — Lane-Level `Cons-GP` Error Audit:
  Runs `conservation_gp_10` (`p_cv = 0.10`) on `DEV_SEEDS` and records ground-truth vs
  physical-baseline (`Cons-GP` & physical anchor) RMSE / MAE / signed bias for
  `halted`, `moving`, `q_eff`, and `down_occ`, sliced by:
  `overall`, `cv_veh == 0`, `cv_veh >= 1`, `true_down_occ >= 40%`, and `true_halted == 0`.

- Part B — Universal Analytical Control Ceiling Audit:
  Evaluates `oracle_gp`, `oracle_mp`, `oracle_sagp_light` (`theta=40, gamma=0.6`),
  `oracle_sagp_strong` (`theta=35, gamma=0.85, down_q_w=0.25`), `oracle_gp_hyst`
  (`switch_hysteresis=2.0`), AND their exact `cons_*` partial-CV counterparts on `DEV_SEEDS`.

STRICT HYGIENE INVARIANTS:
1. Any virgin test seed (`920xxx`, `930xxx`) or non-`DEV_SEEDS` seed triggers an immediate `ValueError`.
2. Stage-0 writes compact `stage0_dev_diagnostic_summary.json` and
   `stage0_dev_diagnostic_report.md` under `--result-dir` with a joint 100 KiB cap.
   The entire result directory must be free of `.npz`/`.pkl` artifacts.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from experiments.tsc_partial_cv_pilot_20261118.cfcmt_cv_model import (
    build_1hop_tls_neighbors,
)
from experiments.tsc_partial_cv_pilot_20261118.cv_sensor import (
    PartialCvObserver,
    select_observed_pressure_phase,
)
from experiments.tsc_latent_queue_transfer_20261203.cfcmt_lq_model import (
    AnalyticalPressureConfig,
    compute_physics_baseline_estimates,
    select_phase_from_lane_estimates,
)
from experiments.tsc_latent_queue_transfer_20261203.lane_features import (
    extract_lane_mechanism_features,
    reconstruct_effective_lane_demand,
)
from experiments.tsc_latent_queue_transfer_20261203.scenario_registry import (
    DEFAULT_EXT_TARGETS_DIR,
    DEFAULT_ROUTE_A_DATA_DIR,
    DEFAULT_ROUTE_A_RESULT_DIR,
    DEFAULT_STAGED_SCENARIOS_DIR,
    DEV_SEEDS,
    SCENARIO_TO_TARGET_FAMILY,
    TARGET_FAMILIES,
    assert_dev_seeds_only,
    audit_result_dir_hygiene,
    resolve_target_scenarios,
    validate_data_and_result_dirs,
)

CONTROL_INTERVAL_SEC = 10
WARMUP_SEC = 60.0
DURATION_SEC = 3600.0
MAX_STAGE0_RESULT_BYTES = 100 * 1024

ERROR_TARGETS: tuple[str, ...] = ("halted", "moving", "q_eff", "down_occ")
ERROR_SLICES: tuple[str, ...] = (
    "overall",
    "cv_veh == 0",
    "cv_veh >= 1",
    "true_down_occ >= 15%",
    "true_down_occ >= 40%",
    "true_halted == 0",
)

UNIVERSAL_LAW_SPECS: dict[str, AnalyticalPressureConfig] = {
    "gp": AnalyticalPressureConfig(
        law="exact_gp",
        down_occ_weight=0.02,
        spillback_threshold=40.0,
        spillback_gamma=0.0,
        down_queue_weight=0.0,
        switch_hysteresis=0.0,
        use_maxred=False,
    ),
    "mp": AnalyticalPressureConfig(
        law="max_pressure",
        down_occ_weight=0.0,
        spillback_threshold=40.0,
        spillback_gamma=0.0,
        down_queue_weight=1.0,
        switch_hysteresis=0.0,
        use_maxred=False,
    ),
    "sagp_light": AnalyticalPressureConfig(
        law="spillback_gp",
        down_occ_weight=0.02,
        spillback_threshold=40.0,
        spillback_gamma=0.60,
        down_queue_weight=0.0,
        switch_hysteresis=0.0,
        use_maxred=False,
    ),
    "sagp_strong": AnalyticalPressureConfig(
        law="spillback_gp",
        down_occ_weight=0.02,
        spillback_threshold=35.0,
        spillback_gamma=0.85,
        down_queue_weight=0.75,
        switch_hysteresis=0.0,
        use_maxred=False,
    ),
    "gp_hyst": AnalyticalPressureConfig(
        law="exact_gp",
        down_occ_weight=0.02,
        spillback_threshold=40.0,
        spillback_gamma=0.0,
        down_queue_weight=0.0,
        switch_hysteresis=2.0,
        use_maxred=False,
    ),
}

STAGE0_POLICIES: tuple[str, ...] = (
    "oracle_gp",
    "oracle_mp",
    "oracle_sagp_light",
    "oracle_sagp_strong",
    "oracle_gp_hyst",
    "cons_gp",
    "cons_mp",
    "cons_sagp_light",
    "cons_sagp_strong",
    "cons_gp_hyst",
)


def validate_stage0_seeds(seeds: Iterable[int]) -> tuple[int, ...]:
    """Refuse any virgin seed (`920xxx`/`930xxx`) or non-`DEV_SEEDS` seed in Stage-0."""
    return assert_dev_seeds_only(seeds, context="stage0_dev_diagnostic")


def _empty_accumulators() -> dict[str, dict[str, dict[str, float]]]:
    return {
        sl: {
            tgt: {"count": 0.0, "sum_err": 0.0, "sum_abs_err": 0.0, "sum_sq_err": 0.0}
            for tgt in ERROR_TARGETS
        }
        for sl in ERROR_SLICES
    }


def accumulate_lane_error_batch(
    acc: dict[str, dict[str, dict[str, float]]],
    *,
    est_map: Mapping[str, np.ndarray],
    true_map: Mapping[str, np.ndarray],
    cv_veh_counts: np.ndarray,
) -> None:
    """Update exact online sufficient statistics (`count`, `sum_err`, `sum_abs_err`, `sum_sq_err`)."""
    y_halted = np.asarray(true_map["halted"], dtype=np.float64)
    y_down_occ = np.asarray(true_map["down_occ"], dtype=np.float64)
    cv_veh = np.asarray(cv_veh_counts, dtype=np.float64)

    masks: dict[str, np.ndarray] = {
        "overall": np.ones_like(y_halted, dtype=bool),
        "cv_veh == 0": cv_veh == 0.0,
        "cv_veh >= 1": cv_veh >= 1.0,
        "true_down_occ >= 15%": y_down_occ >= 15.0,
        "true_down_occ >= 40%": y_down_occ >= 40.0,
        "true_halted == 0": y_halted == 0.0,
    }

    for sl_name, mask in masks.items():
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        for tgt in ERROR_TARGETS:
            diff = np.asarray(est_map[tgt], dtype=np.float64)[mask] - np.asarray(
                true_map[tgt], dtype=np.float64
            )[mask]
            slot = acc[sl_name][tgt]
            slot["count"] += float(cnt)
            slot["sum_err"] += float(np.sum(diff))
            slot["sum_abs_err"] += float(np.sum(np.abs(diff)))
            slot["sum_sq_err"] += float(np.sum(diff * diff))


def merge_error_accumulators(
    accumulators: Sequence[Mapping[str, Mapping[str, Mapping[str, float]]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Pool sufficient statistics across multiple scenarios or seeds."""
    merged = _empty_accumulators()
    for item in accumulators:
        for sl in ERROR_SLICES:
            for tgt in ERROR_TARGETS:
                dst = merged[sl][tgt]
                src = item[sl][tgt]
                dst["count"] += float(src["count"])
                dst["sum_err"] += float(src["sum_err"])
                dst["sum_abs_err"] += float(src["sum_abs_err"])
                dst["sum_sq_err"] += float(src["sum_sq_err"])
    return merged


def finalize_error_metrics(
    acc: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Convert sufficient statistics into compact rounded `(count, rmse, mae, bias)` records."""
    out: dict[str, dict[str, dict[str, float | int]]] = {}
    for sl in ERROR_SLICES:
        out[sl] = {}
        for tgt in ERROR_TARGETS:
            slot = acc[sl][tgt]
            cnt = int(round(float(slot["count"])))
            if cnt <= 0:
                out[sl][tgt] = {"count": 0, "rmse": 0.0, "mae": 0.0, "bias": 0.0}
            else:
                out[sl][tgt] = {
                    "count": cnt,
                    "rmse": round(math.sqrt(float(slot["sum_sq_err"]) / cnt), 4),
                    "mae": round(float(slot["sum_abs_err"]) / cnt, 4),
                    "bias": round(float(slot["sum_err"]) / cnt, 4),
                }
    return out


def _query_ground_truth_lane_arrays(
    sumo_api: Any,
    lane_ids: Sequence[str],
    in_to_out_lanes: Mapping[str, Sequence[str]],
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float], dict[str, float]]:
    """Return offline labels, inlet demand, and outlet occupancy and demand for oracle control."""
    n_lanes = len(lane_ids)
    y_halted = np.zeros(n_lanes, dtype=np.float64)
    y_moving = np.zeros(n_lanes, dtype=np.float64)
    y_q_eff = np.zeros(n_lanes, dtype=np.float64)
    y_down_occ = np.zeros(n_lanes, dtype=np.float64)

    lane_q_eff_dict: dict[str, float] = {}

    out_q_cache: dict[str, float] = {}
    out_occ_cache: dict[str, float] = {}

    def _out_lane_occ_pct(lid: str) -> float:
        if lid not in out_occ_cache:
            h = float(sumo_api.lane.getLastStepHaltingNumber(lid))
            v = float(sumo_api.lane.getLastStepVehicleNumber(lid))
            raw_occ = float(sumo_api.lane.getLastStepOccupancy(lid))
            occ_pct = min(100.0, max(0.0, 100.0 * raw_occ))
            out_q_cache[lid] = h + 0.35 * v + 0.025 * raw_occ
            out_occ_cache[lid] = occ_pct
        return out_occ_cache[lid]

    for idx, lane in enumerate(lane_ids):
        h = float(sumo_api.lane.getLastStepHaltingNumber(lane))
        v = float(sumo_api.lane.getLastStepVehicleNumber(lane))
        raw_occ = float(sumo_api.lane.getLastStepOccupancy(lane))
        mov = max(0.0, v - h)
        q_eff = h + 0.35 * v + 0.025 * raw_occ

        outs = in_to_out_lanes.get(lane, ())
        d_occs = [_out_lane_occ_pct(out_lane) for out_lane in outs]

        y_halted[idx] = h
        y_moving[idx] = mov
        y_q_eff[idx] = q_eff
        y_down_occ[idx] = float(np.mean(d_occs)) if d_occs else 0.0

        lane_q_eff_dict[lane] = q_eff

    return (
        {
            "halted": y_halted,
            "moving": y_moving,
            "q_eff": y_q_eff,
            "down_occ": y_down_occ,
        },
        lane_q_eff_dict,
        out_occ_cache,
        out_q_cache,
    )


def _compute_partial_cv_down_q(
    lane_ids: Sequence[str],
    lane_q_eff: Mapping[str, float],
    observer: PartialCvObserver,
    lane_down_occ: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Estimate downstream effective queue per incoming lane from partial-CV observations."""
    obs_map = observer.observations
    p_cv = observer.p_cv
    down_q: dict[str, float] = {}
    for lane in lane_ids:
        outs = observer.in_to_out_lanes.get(lane, ())
        if not outs:
            down_q[lane] = 0.0
            continue
        vals: list[float] = []
        for out_lane in outs:
            if out_lane in lane_q_eff:
                vals.append(float(lane_q_eff[out_lane]))
            elif out_lane in obs_map:
                o = obs_map[out_lane]
                if lane_down_occ is not None and lane in lane_down_occ:
                    # Convert predicted downstream occupancy (%) on non-incoming
                    # exits/connectors to effective moving-demand scale (`0.35 * v`),
                    # matching Oracle-GP/MP's moving-vehicle weight.
                    occ_pct = min(100.0, max(0.0, float(lane_down_occ[lane])))
                    est_veh = (occ_pct / 100.0) * (max(float(o.lane_length_m), 5.0) / 5.0)
                    vals.append(0.35 * est_veh)
                else:
                    vals.append(
                        max(o.shockwave_queue_est, o.conservation_queue_est)
                        + 0.35 * max(0.0, (o.cv_veh_count - o.cv_halted_count) / p_cv)
                        + 0.025 * min(100.0, o.cv_occ_pct / p_cv)
                    )
        down_q[lane] = float(np.mean(vals)) if vals else 0.0
    return down_q


def run_stage0_cell_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute a single Stage-0 rollout cell (either Part A error audit or Part B control ceiling)."""
    seed = int(task["seed"])
    validate_stage0_seeds((seed,))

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

    part = str(task["part"])
    scenario = str(task["scenario"])
    family = str(task["family"])
    sumocfg = Path(task["sumocfg"])
    policy = str(task["policy"])
    p_cv = float(task.get("p_cv", 0.10))

    sumo_api = load_libsumo()
    phys_acc = _empty_accumulators()
    anchor_acc = _empty_accumulators()
    down_occ_samples: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="cfcmt_stage0_") as tmp_dir:
        tripinfo_path = Path(tmp_dir) / "tripinfo.xml"
        _start_sumo(sumo_api, sumocfg, seed, tripinfo_output=tripinfo_path)

        departed = 0
        arrived = 0
        active_counts: list[float] = []
        pending_counts: list[float] = []
        halted_counts: list[float] = []
        starting_teleports = 0
        collision_incident_keys: set[tuple[str, str, str, str]] = set()
        spillback_lane_steps = 0
        total_lane_steps = 0

        try:
            infos = _tls_phase_infos(sumo_api)
            lanes = _controlled_lane_set(infos)
            up_nb, down_nb, _ = build_1hop_tls_neighbors(infos)
            executors = build_safe_phase_executors(sumo_api, infos)

            obs_p_cv = 1.0 if policy.startswith("oracle_") else p_cv
            observer = PartialCvObserver(
                sumo_api=sumo_api, infos=infos, seed=seed, p_cv=obs_p_cv
            )
            observer.observe_step(sumo_api, dt_sec=1.0)

            begin_time = float(sumo_api.simulation.getTime())
            end_time = begin_time + DURATION_SEC

            while float(sumo_api.simulation.getTime()) < end_time:
                now_t = float(sumo_api.simulation.getTime())
                elapsed = now_t - begin_time

                if part == "part_a":
                    if elapsed + 1e-9 >= WARMUP_SEC:
                        bundle = extract_lane_mechanism_features(
                            infos=infos,
                            observer=observer,
                            up_nb=up_nb,
                            down_nb=down_nb,
                        )
                        phys_pred = compute_physics_baseline_estimates(bundle, observer)
                        true_map, _, _, _ = _query_ground_truth_lane_arrays(
                            sumo_api, bundle.lane_ids, observer.in_to_out_lanes
                        )
                        down_occ_samples.append(true_map["down_occ"].astype(np.float32))
                        cv_veh_counts = np.array(
                            [observer.observations[l].cv_veh_count for l in bundle.lane_ids],
                            dtype=np.float64,
                        )
                        accumulate_lane_error_batch(
                            phys_acc,
                            est_map={
                                "halted": phys_pred.n_halted,
                                "moving": phys_pred.n_moving,
                                "q_eff": phys_pred.q_eff,
                                "down_occ": phys_pred.down_occ,
                            },
                            true_map=true_map,
                            cv_veh_counts=cv_veh_counts,
                        )
                        anchor_q_eff = reconstruct_effective_lane_demand(
                            bundle.anchors["halted"],
                            bundle.anchors["moving"],
                            bundle.lane_lengths,
                        )
                        accumulate_lane_error_batch(
                            anchor_acc,
                            est_map={
                                "halted": bundle.anchors["halted"],
                                "moving": bundle.anchors["moving"],
                                "q_eff": anchor_q_eff,
                                "down_occ": bundle.anchors["down_occ"],
                            },
                            true_map=true_map,
                            cv_veh_counts=cv_veh_counts,
                        )

                    for tls_id in sorted(infos):
                        act = select_observed_pressure_phase(
                            info=infos[tls_id],
                            executor=executors[tls_id],
                            observer=observer,
                            mode="conservation_gp",
                        )
                        executors[tls_id].request(act)
                else:
                    prefix, law_key = policy.split("_", 1)
                    cfg = UNIVERSAL_LAW_SPECS[law_key]
                    if prefix == "oracle":
                        all_in_lanes = observer.incoming_lanes
                        _, lane_q_eff, lane_down_occ_pct, lane_down_q = (
                            _query_ground_truth_lane_arrays(
                                sumo_api, all_in_lanes, observer.in_to_out_lanes
                            )
                        )
                        # Exact GP uses raw SUMO [0,1] occupancy fraction to match frozen _oracle_gp_phase bit-for-bit;
                        # spillback_gp uses true [0,100]% occupancy percentage matching spillback_threshold (e.g., 35-40%).
                        lane_down_occ = (
                            {k: v / 100.0 for k, v in lane_down_occ_pct.items()}
                            if cfg.law == "exact_gp"
                            else lane_down_occ_pct
                        )
                    elif prefix == "cons":
                        bundle = extract_lane_mechanism_features(
                            infos=infos,
                            observer=observer,
                            up_nb=up_nb,
                            down_nb=down_nb,
                        )
                        phys_pred = compute_physics_baseline_estimates(bundle, observer)
                        lane_q_eff = {
                            lid: float(val)
                            for lid, val in zip(bundle.lane_ids, phys_pred.q_eff)
                        }
                        lane_down_occ = {
                            lid: float(val)
                            for lid, val in zip(bundle.lane_ids, phys_pred.down_occ)
                        }
                        lane_down_q = _compute_partial_cv_down_q(
                            bundle.lane_ids, lane_q_eff, observer
                        )
                    else:
                        raise ValueError(f"Unsupported Stage-0 policy: {policy}")

                    for tls_id in sorted(infos):
                        act = select_phase_from_lane_estimates(
                            info=infos[tls_id],
                            executor=executors[tls_id],
                            observer=observer,
                            lane_q_eff=lane_q_eff,
                            lane_down_occ=lane_down_occ,
                            lane_down_q=lane_down_q,
                            config=cfg,
                            downstream_by_out_lane=prefix == "oracle",
                        )
                        executors[tls_id].request(act)

                steps = min(
                    CONTROL_INTERVAL_SEC,
                    max(int(math.ceil(end_time - now_t)), 0),
                )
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
                    starting_teleports += int(
                        sumo_api.simulation.getStartingTeleportNumber()
                    )
                    cols = tuple(sumo_api.simulation.getCollisions())
                    collision_incident_keys.update(
                        _collision_incident_key(c) for c in cols
                    )
                    if t1 >= begin_time + WARMUP_SEC:
                        halted_counts.append(
                            float(
                                sum(
                                    sumo_api.lane.getLastStepHaltingNumber(l)
                                    for l in lanes
                                )
                            )
                        )
                        active_counts.append(float(sumo_api.vehicle.getIDCount()))
                        pending_counts.append(
                            float(len(sumo_api.simulation.getPendingVehicles()))
                        )
                        for l in lanes:
                            total_lane_steps += 1
                            if 100.0 * float(sumo_api.lane.getLastStepOccupancy(l)) >= 40.0:
                                spillback_lane_steps += 1

            pending_end = int(len(sumo_api.simulation.getPendingVehicles()))
            demand_pop = departed + pending_end
            audit = aggregate_phase_audits(executors)
        finally:
            try:
                sumo_api.close()
            except Exception:
                pass

        trip = _parse_tripinfo_metrics(tripinfo_path)

    out: dict[str, Any] = {
        "part": part,
        "family": family,
        "scenario": scenario,
        "seed": seed,
        "policy": policy,
        "p_cv": p_cv,
        "mean_waiting_sec": round(float(trip["mean_tripinfo_waiting_time"]), 4),
        "system_vehicle_hours": round(
            float(sum(a + p for a, p in zip(active_counts, pending_counts))) / 3600.0,
            4,
        ),
        "completion_ratio": round(float(arrived / max(demand_pop, 1)), 4),
        "switch_count": int(audit.get("switches", 0)),
        "spillback_occ40_frac": round(
            float(spillback_lane_steps / max(total_lane_steps, 1)), 5
        ),
        "collision_incidents": int(len(collision_incident_keys)),
        "starting_teleports": int(starting_teleports),
    }
    if part == "part_a":
        out["phys_acc"] = phys_acc
        out["anchor_acc"] = anchor_acc
        if down_occ_samples:
            occ_all = np.concatenate(down_occ_samples)
            clipped_idx = np.clip(np.rint(occ_all * 10.0).astype(np.int64), 0, 1000)
            hist_1001 = np.bincount(clipped_idx, minlength=1001).tolist()
            out["down_occ_hist_1001"] = hist_1001
            out["down_occ_max"] = round(float(np.max(occ_all)), 2)
            out["down_occ_quantiles"] = {
                "p50": round(float(np.percentile(occ_all, 50)), 2),
                "p90": round(float(np.percentile(occ_all, 90)), 2),
                "p95": round(float(np.percentile(occ_all, 95)), 2),
                "p99": round(float(np.percentile(occ_all, 99)), 2),
                "max": round(float(np.max(occ_all)), 2),
            }
    return out


def _pooled_quantiles_from_hist(hist: np.ndarray, pooled_max: float) -> dict[str, float]:
    total = int(np.sum(hist))
    if total <= 0:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": round(float(pooled_max), 2)}
    cdf = np.cumsum(hist)

    def _pct(q: float) -> float:
        target = q * total
        idx = int(np.searchsorted(cdf, target, side="left"))
        return round(min(idx, 1000) / 10.0, 2)

    return {
        "p50": _pct(0.50),
        "p90": _pct(0.90),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
        "max": round(float(pooled_max), 2),
    }


def summarize_stage0_results(
    *,
    seeds: Sequence[int],
    p_cv: float,
    part_a_rows: Sequence[Mapping[str, Any]],
    part_b_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble compact `< 100 KB` Stage-0 summary dictionary."""
    validate_stage0_seeds(seeds)

    # Part A aggregation
    by_scen_phys: dict[str, list[Mapping[str, Any]]] = {}
    by_scen_anc: dict[str, list[Mapping[str, Any]]] = {}
    by_fam_phys: dict[str, list[Mapping[str, Any]]] = {}
    by_fam_anc: dict[str, list[Mapping[str, Any]]] = {}
    all_phys: list[Mapping[str, Any]] = []
    all_anc: list[Mapping[str, Any]] = []

    by_scen_hist: dict[str, np.ndarray] = {}
    by_scen_max: dict[str, float] = {}
    part_a_seed_cells: list[dict[str, Any]] = []
    for r in part_a_rows:
        scen = str(r["scenario"])
        fam = str(r["family"])
        by_scen_phys.setdefault(scen, []).append(r["phys_acc"])
        by_scen_anc.setdefault(scen, []).append(r["anchor_acc"])
        by_fam_phys.setdefault(fam, []).append(r["phys_acc"])
        by_fam_anc.setdefault(fam, []).append(r["anchor_acc"])
        all_phys.append(r["phys_acc"])
        all_anc.append(r["anchor_acc"])
        if "down_occ_hist_1001" in r:
            h_arr = np.asarray(r["down_occ_hist_1001"], dtype=np.int64)
            if scen not in by_scen_hist:
                by_scen_hist[scen] = h_arr.copy()
            else:
                by_scen_hist[scen] += h_arr
        if "down_occ_max" in r:
            by_scen_max[scen] = max(by_scen_max.get(scen, 0.0), float(r["down_occ_max"]))
        elif "down_occ_quantiles" in r:
            by_scen_max[scen] = max(by_scen_max.get(scen, 0.0), float(r["down_occ_quantiles"]["max"]))
        cell_metrics = finalize_error_metrics(r["phys_acc"])["overall"]
        part_a_seed_cells.append(
            {
                "scenario": scen,
                "seed": int(r["seed"]),
                "policy": str(r["policy"]),
                "lane_epochs": int(cell_metrics["q_eff"]["count"]),
                "q_eff_rmse": float(cell_metrics["q_eff"]["rmse"]),
                "down_occ_rmse": float(cell_metrics["down_occ"]["rmse"]),
                "down_occ_max": round(float(r.get("down_occ_max", r.get("down_occ_quantiles", {}).get("max", 0.0))), 2),
            }
        )

    by_scen_down_occ_quantiles = {
        scen: _pooled_quantiles_from_hist(hist_arr, by_scen_max.get(scen, 0.0))
        for scen, hist_arr in sorted(by_scen_hist.items())
    }

    part_a_summary = {
        "pooled_cons_gp_phys": finalize_error_metrics(merge_error_accumulators(all_phys)),
        "pooled_sandwich_anchor": finalize_error_metrics(merge_error_accumulators(all_anc)),
        "by_city_cons_gp_phys": {
            fam: finalize_error_metrics(merge_error_accumulators(accs))
            for fam, accs in sorted(by_fam_phys.items())
        },
        "by_scenario_cons_gp_phys": {
            scen: finalize_error_metrics(merge_error_accumulators(accs))
            for scen, accs in sorted(by_scen_phys.items())
        },
        "by_scenario_down_occ_quantiles": by_scen_down_occ_quantiles,
        "seed_cells": sorted(part_a_seed_cells, key=lambda x: (str(x["scenario"]), int(x["seed"]))),
    }

    # Part B aggregation
    by_scen_pol: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    by_fam_pol: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for r in part_b_rows:
        scen = str(r["scenario"])
        fam = str(r["family"])
        pol = str(r["policy"])
        by_scen_pol.setdefault(scen, {}).setdefault(pol, []).append(r)
        by_fam_pol.setdefault(fam, {}).setdefault(pol, []).append(r)

    def _agg_cells(cells: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
        return {
            "mean_waiting_sec": round(
                float(np.mean([c["mean_waiting_sec"] for c in cells])), 3
            ),
            "system_vehicle_hours": round(
                float(np.mean([c["system_vehicle_hours"] for c in cells])), 3
            ),
            "completion_ratio": round(
                float(np.mean([c["completion_ratio"] for c in cells])), 4
            ),
            "mean_switches": round(
                float(np.mean([c["switch_count"] for c in cells])), 1
            ),
            "spillback_occ40_frac": round(
                float(np.mean([c["spillback_occ40_frac"] for c in cells])), 5
            ),
            "collision_incidents": int(sum(int(c["collision_incidents"]) for c in cells)),
        }

    scenario_table: dict[str, dict[str, Any]] = {}
    for scen in sorted(by_scen_pol):
        scenario_table[scen] = {
            pol: _agg_cells(items) for pol, items in sorted(by_scen_pol[scen].items())
        }

    city_table: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_fam_pol):
        # Equal scenario-average per seed, then mean across dev seeds
        city_table[fam] = {}
        for pol, items in sorted(by_fam_pol[fam].items()):
            city_table[fam][pol] = _agg_cells(items)

    equal_3city: dict[str, dict[str, float]] = {}
    present_fams = [f for f in ("la", "jinan", "saltlake") if f in city_table]
    for pol in STAGE0_POLICIES:
        if present_fams and all(pol in city_table[f] for f in present_fams):
            equal_3city[pol] = {
                "mean_waiting_sec": round(
                    float(np.mean([city_table[f][pol]["mean_waiting_sec"] for f in present_fams])),
                    3,
                ),
                "system_vehicle_hours": round(
                    float(
                        np.mean([city_table[f][pol]["system_vehicle_hours"] for f in present_fams])
                    ),
                    3,
                ),
                "completion_ratio": round(
                    float(np.mean([city_table[f][pol]["completion_ratio"] for f in present_fams])),
                    4,
                ),
            }

    # Recommend universal SAGP law strictly from dev-seed Oracle + Cons-GP joint ranking
    candidate_sagp_keys = ("sagp_light", "sagp_strong", "gp_hyst", "gp")
    best_law_key = "sagp_light"
    best_score = float("inf")
    for lkey in candidate_sagp_keys:
        o_pol = f"oracle_{lkey}"
        c_pol = f"cons_{lkey}"
        if o_pol in equal_3city and c_pol in equal_3city:
            joint_wait = (
                0.5 * equal_3city[o_pol]["mean_waiting_sec"]
                + 0.5 * equal_3city[c_pol]["mean_waiting_sec"]
            )
            if joint_wait < best_score:
                best_score = joint_wait
                best_law_key = lkey

    compact_rows = [
        {
            "scenario": r["scenario"],
            "seed": r["seed"],
            "policy": r["policy"],
            "wait_s": r["mean_waiting_sec"],
            "veh_h": r["system_vehicle_hours"],
            "comp": r["completion_ratio"],
            "sw": r["switch_count"],
        }
        for r in sorted(
            part_b_rows, key=lambda x: (str(x["scenario"]), str(x["policy"]), int(x["seed"]))
        )
    ]

    return {
        "diagnostic_split": "dev_only",
        "seeds": list(seeds),
        "virgin_seeds_touched": False,
        "p_cv": float(p_cv),
        "universal_law_configs": {k: asdict(v) for k, v in UNIVERSAL_LAW_SPECS.items()},
        "recommended_universal_sagp_key": best_law_key,
        "recommended_universal_sagp_config": asdict(UNIVERSAL_LAW_SPECS[best_law_key]),
        "part_a_lane_error_audit": part_a_summary,
        "part_b_control_ceiling_audit": {
            "equal_weight_3city": equal_3city,
            "by_city": city_table,
            "by_scenario": scenario_table,
            "seed_cells": compact_rows,
        },
    }


def render_stage0_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render concise human-readable Markdown report (`< 15 KB`) for `--result-dir`."""
    lines: list[str] = [
        "# Stage-0 Dev-Only Diagnostic Report (`CFCMT-LQ`)",
        "",
        f"- **Seeds**: `{summary['seeds']}` (`virgin_seeds_touched = {summary['virgin_seeds_touched']}`)",
        f"- **CV Penetration**: `p_cv = {summary['p_cv']:.2f}`",
        f"- **Recommended Universal SAGP Key (Dev-Only)**: `{summary['recommended_universal_sagp_key']}`",
        "",
        "## Part A: Pooled Lane-Level `Cons-GP` Estimation Error across 6 Target Scenarios",
        "",
        "| Slice | Lane-Epochs | `halted` RMSE / Bias | `moving` RMSE / Bias | `q_eff` RMSE / Bias | `down_occ` RMSE / Bias |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    pooled = summary["part_a_lane_error_audit"]["pooled_cons_gp_phys"]
    for sl in ERROR_SLICES:
        row = pooled[sl]
        cnt = row["q_eff"]["count"]
        lines.append(
            f"| `{sl}` | {cnt} "
            f"| {row['halted']['rmse']:.2f} ({row['halted']['bias']:+.2f}) "
            f"| {row['moving']['rmse']:.2f} ({row['moving']['bias']:+.2f}) "
            f"| {row['q_eff']['rmse']:.2f} ({row['q_eff']['bias']:+.2f}) "
            f"| {row['down_occ']['rmse']:.2f} ({row['down_occ']['bias']:+.2f}) |"
        )

    q_by_scen = summary["part_a_lane_error_audit"].get("by_scenario_down_occ_quantiles")
    if q_by_scen:
        lines.extend(
            [
                "",
                "## Part A2: Downstream Occupancy Quantiles (`true_down_occ`, %)",
                "",
                "| Scenario | p50 | p90 | p95 | p99 | max |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for scen, qm in sorted(q_by_scen.items()):
            lines.append(
                f"| `{scen}` | {qm['p50']:.2f} | {qm['p90']:.2f} | {qm['p95']:.2f} | {qm['p99']:.2f} | {qm['max']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Part B: Universal Analytical Control Ceiling Audit (3-City Equal-Weight Dev Means)",
            "",
            "| Policy | 3-City Mean Waiting (s) | 3-City System Veh-Hours | Completion Ratio |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    eq3 = summary["part_b_control_ceiling_audit"]["equal_weight_3city"]
    for pol in STAGE0_POLICIES:
        if pol in eq3:
            m = eq3[pol]
            lines.append(
                f"| `{pol}` | {m['mean_waiting_sec']:.2f} | {m['system_vehicle_hours']:.2f} | {m['completion_ratio']:.4f} |"
            )

    by_scen = summary["part_b_control_ceiling_audit"]["by_scenario"]
    if by_scen:
        lines.extend(
            [
                "",
                "## Per-Scenario Mean Waiting Time (s) on Dev Seeds",
                "",
                "| Scenario | `oracle_gp` | `oracle_sagp_light` | `oracle_sagp_strong` | `oracle_gp_hyst` | `cons_gp` | `cons_sagp_light` | `cons_sagp_strong` | `cons_gp_hyst` |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        cols = (
            "oracle_gp",
            "oracle_sagp_light",
            "oracle_sagp_strong",
            "oracle_gp_hyst",
            "cons_gp",
            "cons_sagp_light",
            "cons_sagp_strong",
            "cons_gp_hyst",
        )
        for scen, pmap in sorted(by_scen.items()):
            vals = [
                f"{pmap[c]['mean_waiting_sec']:.2f}" if c in pmap else "—"
                for c in cols
            ]
            lines.append(f"| `{scen}` | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def _p_tag(p_cv: float) -> str:
    """Use percent tags for whole percents and retain exact fractional values."""
    pct = round(p_cv * 100)
    if p_cv == pct / 100:
        return f"p{pct}"
    return f"p{p_cv!r}"


def run_stage0_dev_diagnostic(
    *,
    data_dir: Path,
    result_dir: Path,
    staged_scenarios_dir: Path = DEFAULT_STAGED_SCENARIOS_DIR,
    ext_targets_dir: Path = DEFAULT_EXT_TARGETS_DIR,
    seeds: Sequence[int] = DEV_SEEDS,
    p_cv: float = 0.10,
    workers: int = 12,
    enable_resume: bool = True,
) -> dict[str, Any]:
    """Run Stage-0 Parts A and B and write compact diagnostic outputs."""
    checked_seeds = validate_stage0_seeds(seeds)
    p_cv = float(p_cv)
    if not 0.0 < p_cv <= 1.0:
        raise ValueError(f"p_cv must be in (0, 1], got {p_cv}")
    d_dir, r_dir = validate_data_and_result_dirs(data_dir, result_dir)
    ptag = _p_tag(p_cv)
    ckpt_dir = d_dir / "stage0_checkpoints" / ptag
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    target_scens = resolve_target_scenarios(
        staged_scenarios_dir=staged_scenarios_dir,
        ext_targets_dir=ext_targets_dir,
        must_exist=True,
    )

    tasks: list[dict[str, Any]] = []
    for scen, cfg_path in target_scens.items():
        fam = SCENARIO_TO_TARGET_FAMILY[scen]
        for seed in checked_seeds:
            tasks.append(
                {
                    "part": "part_a",
                    "family": fam,
                    "scenario": scen,
                    "sumocfg": str(cfg_path),
                    "seed": seed,
                    "policy": "conservation_gp_10",
                    "p_cv": p_cv,
                }
            )
            for pol in STAGE0_POLICIES:
                tasks.append(
                    {
                        "part": "part_b",
                        "family": fam,
                        "scenario": scen,
                        "sumocfg": str(cfg_path),
                        "seed": seed,
                        "policy": pol,
                        "p_cv": p_cv,
                    }
                )

    completed_rows: list[dict[str, Any]] = []
    pending_tasks: list[tuple[Path, dict[str, Any]]] = []
    checkpoint_fields = ("part", "scenario", "seed", "p_cv", "policy")
    for t in tasks:
        ckpt_file = (
            ckpt_dir / f"{t['part']}_{t['scenario']}_s{t['seed']}_{t['policy']}_{ptag}.json"
        )
        if enable_resume and ckpt_file.is_file():
            try:
                row = json.loads(ckpt_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                row = None
            if isinstance(row, dict) and all(
                row.get(key) == t[key] for key in checkpoint_fields
            ):
                if t["part"] == "part_a":
                    phys_acc = row.get("phys_acc")
                    if (
                        not isinstance(phys_acc, dict)
                        or not all(sl in phys_acc for sl in ERROR_SLICES)
                        or "down_occ_hist_1001" not in row
                        or "down_occ_max" not in row
                    ):
                        row = None
                if row is not None:
                    completed_rows.append(row)
                    continue
        pending_tasks.append((ckpt_file, t))

    total_cells = len(tasks)
    done_cells = len(completed_rows)
    print(
        f"SCHEDULEURM_PROGRESS stage=stage0_dev done={done_cells}/{total_cells} "
        f"pct={100.0 * done_cells / max(total_cells, 1):.1f}",
        flush=True,
    )

    if pending_tasks:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
            fut_map = {
                pool.submit(run_stage0_cell_worker, task): ckpt_path
                for ckpt_path, task in pending_tasks
            }
            for fut in as_completed(fut_map):
                ckpt_path = fut_map[fut]
                row = fut.result()
                ckpt_path.write_text(json.dumps(row), encoding="utf-8")
                completed_rows.append(row)
                done_cells += 1
                if done_cells % 10 == 0 or done_cells == total_cells:
                    print(
                        f"SCHEDULEURM_PROGRESS stage=stage0_dev done={done_cells}/{total_cells} "
                        f"pct={100.0 * done_cells / max(total_cells, 1):.1f} "
                        f"cell={row['part']}:{row['scenario']}:{row['policy']}:s{row['seed']}",
                        flush=True,
                    )

    part_a_rows = [r for r in completed_rows if r["part"] == "part_a"]
    part_b_rows = [r for r in completed_rows if r["part"] == "part_b"]
    summary = summarize_stage0_results(
        seeds=checked_seeds,
        p_cv=p_cv,
        part_a_rows=part_a_rows,
        part_b_rows=part_b_rows,
    )

    json_path = r_dir / "stage0_dev_diagnostic_summary.json"
    md_path = r_dir / "stage0_dev_diagnostic_report.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_stage0_markdown_report(summary), encoding="utf-8")

    hygiene = audit_result_dir_hygiene(
        r_dir,
        max_total_bytes=MAX_STAGE0_RESULT_BYTES,
        size_limit_files=(json_path.name, md_path.name),
    )
    print(
        f"SAVED_STAGE0_DIAGNOSTIC json={json_path} md={md_path} bytes={hygiene['total_bytes']}",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_ROUTE_A_DATA_DIR / "stage0_dev",
        help="Server-only directory for Stage-0 per-cell resume checkpoints.",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_ROUTE_A_RESULT_DIR / "stage0_dev",
        help="Compact (< 100 KB) summary output directory suitable for git pullback.",
    )
    parser.add_argument(
        "--staged-scenarios-dir",
        type=Path,
        default=DEFAULT_STAGED_SCENARIOS_DIR,
    )
    parser.add_argument(
        "--ext-targets-dir",
        type=Path,
        default=DEFAULT_EXT_TARGETS_DIR,
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEV_SEEDS),
        help="Strictly DEV_SEEDS = (7077, 8087) only; virgin seeds raise ValueError.",
    )
    parser.add_argument("--p-cv", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--enable-resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    validate_stage0_seeds(args.seeds)
    run_stage0_dev_diagnostic(
        data_dir=args.data_dir,
        result_dir=args.result_dir,
        staged_scenarios_dir=args.staged_scenarios_dir,
        ext_targets_dir=args.ext_targets_dir,
        seeds=args.seeds,
        p_cv=args.p_cv,
        workers=args.workers,
        enable_resume=args.enable_resume,
    )


if __name__ == "__main__":
    main()

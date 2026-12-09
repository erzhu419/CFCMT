"""Topology-invariant causal lane feature extraction for Route-A CFCMT-LQ.

Strict Non-Leakage Invariant:
- Extracts features strictly from causal `PartialCvObserver` observations, static lane
  geometry cached in the observer, TLS link topology (`infos`), and 1-hop intersection
  neighbor graphs (`up_nb`, `down_nb`).
- Never queries simulator ground truth or unequipped vehicles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

JAM_SPACING_M: float = 7.5
VEH_EFFECTIVE_LENGTH_M: float = 5.0

# Static road-geometry covariates that identify source cities (`Hangzhou=700m`,
# `SaltLake=200m`, `LA/Atlanta~50-115m`). Excluded from CFCMT-LQ causal mechanism
# heads (where geometry enters strictly via physics anchors, sandwich capacity
# bounds, and dimensionless ratios), while retained in `DENSE_FEATURE_NAMES` for
# the capacity-matched non-causal `Dense-H2O-LQ` baseline.
STATIC_GEOMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "lane_length_m",
    "speed_limit_mps",
    "lane_cap",
    "freeflow_tt",
    "down_lane_length",
)

HALTED_FEATURE_NAMES: tuple[str, ...] = (
    "cv_halted_count",
    "cv_halted_inv_p",
    "cv_slow_inv_p",
    "cv_veh_inv_p",
    "shockwave_queue_est",
    "conservation_queue_est",
    "anchor_halted",
    "anchor_halted_cap_ratio",
    "red_elapsed_sec",
    "green_elapsed_sec",
    "is_green_now",
    "sec_since_last_cv",
    "cv_max_halt_dist_ratio",
    "red_window_max_halt_dist_ratio",
    "ema_arrival_rate_60s",
    "ema_arrival_rate_300s",
    "cv_wait_sec_sum_inv_p",
    "cv_wait_sec_max",
    "expected_red_arrivals",
    "sibling_mean_cons_q",
    "sibling_max_cons_q",
    "sibling_cv_halted_rate",
    "p_cv",
    "has_cv_flag",
    "has_halted_cv_flag",
    "down_cons_q_ratio",
    "cv_occ_inv_p",
    "down_cv_halted_inv_p",
)

MOVING_FEATURE_NAMES: tuple[str, ...] = (
    "cv_moving_count",
    "cv_moving_inv_p",
    "cv_slow_only_inv_p",
    "cv_speed_ratio",
    "ema_arrival_rate_60s",
    "ema_arrival_rate_300s",
    "expected_ff_moving",
    "is_green_now",
    "green_elapsed_sec",
    "red_elapsed_sec",
    "sec_since_last_cv",
    "up_nb_mean_cons_q",
    "up_nb_mean_arrival_rate",
    "cv_occ_inv_p",
    "p_cv",
    "has_cv_flag",
)

DOWN_OCC_FEATURE_NAMES: tuple[str, ...] = (
    "down_cv_veh_inv_p",
    "down_cv_halted_inv_p",
    "down_cv_slow_inv_p",
    "down_cv_occ_inv_p",
    "down_shockwave_q",
    "down_cons_q",
    "down_cap_ratio",
    "down_speed_ratio",
    "down_red_elapsed",
    "down_green_elapsed",
    "down_sec_since_cv",
    "down_ema_rate_300s",
    "down_nb_mean_cons_q",
    "p_cv",
    "has_down_lanes",
)

DENSE_DECONF_FEATURE_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        HALTED_FEATURE_NAMES
        + MOVING_FEATURE_NAMES
        + DOWN_OCC_FEATURE_NAMES
    )
)

DENSE_FEATURE_NAMES: tuple[str, ...] = tuple(
    dict.fromkeys(
        DENSE_DECONF_FEATURE_NAMES
        + STATIC_GEOMETRY_FEATURE_NAMES
    )
)

DENSE_DECONF_COL_INDICES: tuple[int, ...] = tuple(
    DENSE_FEATURE_NAMES.index(name) for name in DENSE_DECONF_FEATURE_NAMES
)

MECHANISM_FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    "halted": HALTED_FEATURE_NAMES,
    "moving": MOVING_FEATURE_NAMES,
    "down_occ": DOWN_OCC_FEATURE_NAMES,
    "dense_deconf": DENSE_DECONF_FEATURE_NAMES,
    "dense": DENSE_FEATURE_NAMES,
}


@dataclass(frozen=True)
class LaneFeatureBundle:
    """Topology-invariant lane feature matrices and physical sandwich bounds."""

    lane_ids: tuple[str, ...]
    X_halted: np.ndarray
    X_moving: np.ndarray
    X_down_occ: np.ndarray
    X_dense: np.ndarray
    anchors: dict[str, np.ndarray]
    lower_bounds: dict[str, np.ndarray]
    upper_bounds: dict[str, np.ndarray]
    lane_lengths: np.ndarray


def reconstruct_effective_lane_demand(
    n_halted: np.ndarray | Sequence[float],
    n_moving: np.ndarray | Sequence[float],
    lane_lengths: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Reconstruct effective lane demand matching `Oracle-GP` (`1.35*N_h + 0.35*N_m + 0.025*O_frac`).

    SUMO's `lane.getLastStepOccupancy` returns occupancy as a fraction in `[0, 1]`.
    """
    h = np.asarray(n_halted, dtype=np.float64)
    m = np.asarray(n_moving, dtype=np.float64)
    lengths = np.maximum(np.asarray(lane_lengths, dtype=np.float64), 5.0)
    occ_frac = np.clip(
        VEH_EFFECTIVE_LENGTH_M * (h + m) / lengths,
        0.0,
        1.0,
    )
    return 1.35 * h + 0.35 * m + 0.025 * occ_frac


def _resolve_incoming_lanes(infos: Mapping[str, Any], observer: Any) -> tuple[str, ...]:
    obs_incoming = getattr(observer, "incoming_lanes", None)
    if obs_incoming:
        return tuple(str(lane) for lane in obs_incoming)

    incoming: set[str] = set()
    for info in infos.values():
        info_lanes = getattr(info, "incoming_lanes", None)
        if info_lanes:
            for lane in info_lanes:
                incoming.add(str(lane))
            continue
        for link_group in getattr(info, "controlled_links", ()):
            if link_group and link_group[0]:
                incoming.add(str(link_group[0][0]))
    return tuple(sorted(incoming))


def _build_lane_to_tls_map(infos: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    lane_tls: dict[str, list[str]] = {}
    for tls_id in sorted(infos):
        info = infos[tls_id]
        tid = str(tls_id)
        info_lanes = getattr(info, "incoming_lanes", None)
        if info_lanes:
            lanes = [str(lane) for lane in info_lanes]
        else:
            lanes = [
                str(lg[0][0])
                for lg in getattr(info, "controlled_links", ())
                if lg and lg[0]
            ]
        for lane in lanes:
            bucket = lane_tls.setdefault(lane, [])
            if tid not in bucket:
                bucket.append(tid)
    return {lane: tuple(tids) for lane, tids in lane_tls.items()}


def extract_lane_mechanism_features(
    *,
    infos: Mapping[str, Any],
    observer: Any,
    up_nb: Mapping[str, Sequence[str]],
    down_nb: Mapping[str, Sequence[str]],
) -> LaneFeatureBundle:
    """Extract causal mechanism parent matrices and deterministic sandwich bounds."""
    obs_map = observer.observations
    p_cv = max(float(observer.p_cv), 1e-6)
    in_to_out = getattr(observer, "in_to_out_lanes", {})

    lane_ids = tuple(l for l in _resolve_incoming_lanes(infos, observer) if l in obs_map)
    n_lanes = len(lane_ids)

    d_h = len(HALTED_FEATURE_NAMES)
    d_m = len(MOVING_FEATURE_NAMES)
    d_d = len(DOWN_OCC_FEATURE_NAMES)
    d_all = len(DENSE_FEATURE_NAMES)

    X_halted = np.zeros((n_lanes, d_h), dtype=np.float64)
    X_moving = np.zeros((n_lanes, d_m), dtype=np.float64)
    X_down_occ = np.zeros((n_lanes, d_d), dtype=np.float64)
    X_dense = np.zeros((n_lanes, d_all), dtype=np.float64)

    anchor_h = np.zeros(n_lanes, dtype=np.float64)
    anchor_m = np.zeros(n_lanes, dtype=np.float64)
    anchor_d = np.zeros(n_lanes, dtype=np.float64)

    lb_h = np.zeros(n_lanes, dtype=np.float64)
    lb_m = np.zeros(n_lanes, dtype=np.float64)
    lb_d = np.zeros(n_lanes, dtype=np.float64)

    ub_h = np.zeros(n_lanes, dtype=np.float64)
    ub_m = np.zeros(n_lanes, dtype=np.float64)
    ub_d = np.full(n_lanes, 100.0, dtype=np.float64)

    lane_lengths = np.zeros(n_lanes, dtype=np.float64)

    if n_lanes == 0:
        return LaneFeatureBundle(
            lane_ids=(),
            X_halted=X_halted,
            X_moving=X_moving,
            X_down_occ=X_down_occ,
            X_dense=X_dense,
            anchors={"halted": anchor_h, "moving": anchor_m, "down_occ": anchor_d},
            lower_bounds={"halted": lb_h, "moving": lb_m, "down_occ": lb_d},
            upper_bounds={"halted": ub_h, "moving": ub_m, "down_occ": ub_d},
            lane_lengths=lane_lengths,
        )

    lane_to_tls = _build_lane_to_tls_map(infos)

    # Group incoming lanes by approach edge (`edge_idx` -> `edge`) for sibling cues
    edge_to_lanes: dict[str, list[str]] = {}
    for lane in lane_ids:
        edge = lane.rsplit("_", 1)[0]
        edge_to_lanes.setdefault(edge, []).append(lane)

    # Precompute 1-hop TLS neighbor summaries strictly from `obs_map`
    tls_up_summary: dict[str, tuple[float, float]] = {}
    tls_down_summary: dict[str, float] = {}
    for tls_id in infos:
        tid = str(tls_id)
        up_cons: list[float] = []
        up_arr: list[float] = []
        for utls in up_nb.get(tid, ()):
            u_info = infos.get(str(utls))
            if u_info is None:
                continue
            for ul in getattr(u_info, "incoming_lanes", ()):
                u_obs = obs_map.get(str(ul))
                if u_obs is not None:
                    up_cons.append(float(u_obs.conservation_queue_est))
                    up_arr.append(float(u_obs.ema_arrival_rate_60s))
        tls_up_summary[tid] = (
            float(np.mean(up_cons)) if up_cons else 0.0,
            float(np.mean(up_arr)) if up_arr else 0.0,
        )

        down_cons: list[float] = []
        for dtls in down_nb.get(tid, ()):
            d_info = infos.get(str(dtls))
            if d_info is None:
                continue
            for dl in getattr(d_info, "incoming_lanes", ()):
                d_obs = obs_map.get(str(dl))
                if d_obs is not None:
                    down_cons.append(float(d_obs.conservation_queue_est))
        tls_down_summary[tid] = float(np.mean(down_cons)) if down_cons else 0.0

    dense_col_idx = {name: i for i, name in enumerate(DENSE_FEATURE_NAMES)}

    for idx, lane in enumerate(lane_ids):
        obs = obs_map[lane]
        length = max(float(obs.lane_length_m), 5.0)
        vmax = max(float(obs.speed_limit_mps), 1.0)
        lane_cap = length / JAM_SPACING_M
        freeflow_tt = length / vmax

        cv_veh = float(obs.cv_veh_count)
        cv_halted = float(obs.cv_halted_count)
        cv_slow = float(obs.cv_slow_count)
        cv_moving = max(0.0, cv_veh - cv_halted)

        cv_halted_inv_p = cv_halted / p_cv
        cv_slow_inv_p = cv_slow / p_cv
        cv_veh_inv_p = cv_veh / p_cv
        cv_moving_inv_p = cv_moving / p_cv
        cv_slow_only_inv_p = max(0.0, cv_slow - cv_halted) / p_cv
        cv_speed_ratio = float(obs.cv_mean_speed_mps) / vmax
        cv_occ_pct = float(obs.cv_occ_pct)
        cv_occ_inv_p = cv_occ_pct / p_cv

        sw_q = float(obs.shockwave_queue_est)
        cons_q = float(obs.conservation_queue_est)
        raw_anchor_halted = max(sw_q, cons_q)

        red_elapsed = float(obs.red_elapsed_sec)
        green_elapsed = float(obs.green_elapsed_sec)
        is_green = 1.0 if bool(obs.is_green_now) else 0.0
        sec_since_cv = float(obs.sec_since_last_cv)
        max_halt_dist = float(obs.cv_max_halt_dist_m)
        red_win_halt_dist = float(obs.red_window_max_halt_dist_m)
        ema_60 = float(obs.ema_arrival_rate_60s)
        ema_300 = float(obs.ema_arrival_rate_300s)
        wait_sum_inv_p = float(obs.cv_wait_sec_sum) / p_cv
        wait_max = float(obs.cv_wait_sec_max)

        expected_red_arrivals = ema_300 * red_elapsed
        expected_ff_moving = ema_60 * freeflow_tt
        has_cv_flag = 1.0 if cv_veh > 0.0 else 0.0
        has_halted_cv_flag = 1.0 if cv_halted > 0.0 else 0.0

        # Approach sibling cues
        edge = lane.rsplit("_", 1)[0]
        other_sibs = [s for s in edge_to_lanes.get(edge, ()) if s != lane]
        if other_sibs:
            sib_cons = [float(obs_map[s].conservation_queue_est) for s in other_sibs]
            sib_halt = [float(obs_map[s].cv_halted_count) / p_cv for s in other_sibs]
            sibling_mean_cons_q = float(np.mean(sib_cons))
            sibling_max_cons_q = float(np.max(sib_cons))
            sibling_cv_halted_rate = float(np.mean(sib_halt))
        else:
            sibling_mean_cons_q = cons_q
            sibling_max_cons_q = cons_q
            sibling_cv_halted_rate = cv_halted_inv_p

        # 1-hop intersection neighbor cues
        controlling_tids = lane_to_tls.get(lane, ())
        if controlling_tids:
            up_nb_mean_cons_q = float(
                np.mean([tls_up_summary.get(t, (0.0, 0.0))[0] for t in controlling_tids])
            )
            up_nb_mean_arrival_rate = float(
                np.mean([tls_up_summary.get(t, (0.0, 0.0))[1] for t in controlling_tids])
            )
            down_nb_mean_cons_q = float(
                np.mean([tls_down_summary.get(t, 0.0) for t in controlling_tids])
            )
        else:
            up_nb_mean_cons_q = 0.0
            up_nb_mean_arrival_rate = 0.0
            down_nb_mean_cons_q = 0.0

        # Outgoing / downstream link telemetry (M2 + M1a spillback cue)
        out_lanes = [str(o) for o in in_to_out.get(lane, ()) if str(o) in obs_map]
        if out_lanes:
            has_down_lanes = 1.0
            out_obs_list = [obs_map[o] for o in out_lanes]
            down_cv_occ_pct = float(np.mean([float(o.cv_occ_pct) for o in out_obs_list]))
            down_cv_veh_inv_p = float(
                np.mean([float(o.cv_veh_count) / p_cv for o in out_obs_list])
            )
            down_cv_halted_inv_p = float(
                np.mean([float(o.cv_halted_count) / p_cv for o in out_obs_list])
            )
            down_cv_slow_inv_p = float(
                np.mean([float(o.cv_slow_count) / p_cv for o in out_obs_list])
            )
            down_cv_occ_inv_p = down_cv_occ_pct / p_cv
            down_shockwave_q = float(
                np.mean([float(o.shockwave_queue_est) for o in out_obs_list])
            )
            down_cons_q = float(
                np.mean([float(o.conservation_queue_est) for o in out_obs_list])
            )
            down_lane_length = float(
                np.mean([max(float(o.lane_length_m), 5.0) for o in out_obs_list])
            )
            down_cap = max(down_lane_length / JAM_SPACING_M, 1e-6)
            down_cap_ratio = max(down_shockwave_q, down_cons_q) / down_cap
            down_cons_q_ratio = down_cons_q / down_cap
            down_speed_ratio = float(
                np.mean(
                    [
                        float(o.cv_mean_speed_mps) / max(float(o.speed_limit_mps), 1.0)
                        for o in out_obs_list
                    ]
                )
            )
            down_red_elapsed = float(
                np.mean([float(o.red_elapsed_sec) for o in out_obs_list])
            )
            down_green_elapsed = float(
                np.mean([float(o.green_elapsed_sec) for o in out_obs_list])
            )
            down_sec_since_cv = float(
                np.mean([float(o.sec_since_last_cv) for o in out_obs_list])
            )
            down_ema_rate_300s = float(
                np.mean([float(o.ema_arrival_rate_300s) for o in out_obs_list])
            )
        else:
            has_down_lanes = 0.0
            down_cv_occ_pct = 0.0
            down_cv_veh_inv_p = 0.0
            down_cv_halted_inv_p = 0.0
            down_cv_slow_inv_p = 0.0
            down_cv_occ_inv_p = 0.0
            down_shockwave_q = 0.0
            down_cons_q = 0.0
            down_lane_length = length
            down_cap_ratio = 0.0
            down_cons_q_ratio = 0.0
            down_speed_ratio = 1.0
            down_red_elapsed = 0.0
            down_green_elapsed = 0.0
            down_sec_since_cv = 0.0
            down_ema_rate_300s = 0.0

        # Physical sandwich bounds & physical anchors
        lane_lb_h = max(cv_halted, max_halt_dist / JAM_SPACING_M)
        lane_ub_h = max(lane_cap, lane_lb_h)
        lane_anchor_h = float(np.clip(raw_anchor_halted, lane_lb_h, lane_ub_h))

        lane_lb_m = cv_moving
        lane_ub_m = max(lane_cap, lane_lb_m)
        lane_anchor_m = float(
            np.clip(
                0.5 * (lane_lb_m / p_cv) + 0.5 * expected_ff_moving,
                lane_lb_m,
                lane_ub_m,
            )
        )

        lane_lb_d = float(np.clip(down_cv_occ_pct, 0.0, 100.0))
        lane_ub_d = 100.0
        if has_down_lanes > 0.5:
            phys_down_occ = max(
                down_cv_occ_pct / p_cv,
                100.0
                * VEH_EFFECTIVE_LENGTH_M
                * max(down_shockwave_q, down_cons_q)
                / max(down_lane_length, 5.0),
            )
            lane_anchor_d = float(np.clip(phys_down_occ, lane_lb_d, lane_ub_d))
        else:
            lane_anchor_d = 0.0

        lane_lengths[idx] = length
        lb_h[idx] = lane_lb_h
        ub_h[idx] = lane_ub_h
        anchor_h[idx] = lane_anchor_h

        lb_m[idx] = lane_lb_m
        ub_m[idx] = lane_ub_m
        anchor_m[idx] = lane_anchor_m

        lb_d[idx] = lane_lb_d
        ub_d[idx] = lane_ub_d
        anchor_d[idx] = lane_anchor_d

        feat_vals: dict[str, float] = {
            "lane_length_m": length,
            "speed_limit_mps": vmax,
            "lane_cap": lane_cap,
            "cv_halted_count": cv_halted,
            "cv_halted_inv_p": cv_halted_inv_p,
            "cv_slow_inv_p": cv_slow_inv_p,
            "cv_veh_inv_p": cv_veh_inv_p,
            "shockwave_queue_est": sw_q,
            "conservation_queue_est": cons_q,
            "anchor_halted": raw_anchor_halted,
            "anchor_halted_cap_ratio": float(
                np.clip(raw_anchor_halted / max(lane_cap, 1e-6), 0.0, 2.0)
            ),
            "red_elapsed_sec": red_elapsed,
            "green_elapsed_sec": green_elapsed,
            "is_green_now": is_green,
            "sec_since_last_cv": sec_since_cv,
            "cv_max_halt_dist_ratio": max_halt_dist / length,
            "red_window_max_halt_dist_ratio": red_win_halt_dist / length,
            "ema_arrival_rate_60s": ema_60,
            "ema_arrival_rate_300s": ema_300,
            "cv_wait_sec_sum_inv_p": wait_sum_inv_p,
            "cv_wait_sec_max": wait_max,
            "expected_red_arrivals": expected_red_arrivals,
            "sibling_mean_cons_q": sibling_mean_cons_q,
            "sibling_max_cons_q": sibling_max_cons_q,
            "sibling_cv_halted_rate": sibling_cv_halted_rate,
            "p_cv": p_cv,
            "has_cv_flag": has_cv_flag,
            "has_halted_cv_flag": has_halted_cv_flag,
            "down_cons_q_ratio": down_cons_q_ratio,
            "freeflow_tt": freeflow_tt,
            "cv_moving_count": cv_moving,
            "cv_moving_inv_p": cv_moving_inv_p,
            "cv_slow_only_inv_p": cv_slow_only_inv_p,
            "cv_speed_ratio": cv_speed_ratio,
            "expected_ff_moving": expected_ff_moving,
            "up_nb_mean_cons_q": up_nb_mean_cons_q,
            "up_nb_mean_arrival_rate": up_nb_mean_arrival_rate,
            "cv_occ_inv_p": cv_occ_inv_p,
            "down_cv_veh_inv_p": down_cv_veh_inv_p,
            "down_cv_halted_inv_p": down_cv_halted_inv_p,
            "down_cv_slow_inv_p": down_cv_slow_inv_p,
            "down_cv_occ_inv_p": down_cv_occ_inv_p,
            "down_shockwave_q": down_shockwave_q,
            "down_cons_q": down_cons_q,
            "down_cap_ratio": down_cap_ratio,
            "down_speed_ratio": down_speed_ratio,
            "down_red_elapsed": down_red_elapsed,
            "down_green_elapsed": down_green_elapsed,
            "down_sec_since_cv": down_sec_since_cv,
            "down_ema_rate_300s": down_ema_rate_300s,
            "down_lane_length": down_lane_length,
            "down_nb_mean_cons_q": down_nb_mean_cons_q,
            "has_down_lanes": has_down_lanes,
        }

        for col_i, fname in enumerate(HALTED_FEATURE_NAMES):
            X_halted[idx, col_i] = feat_vals[fname]
        for col_i, fname in enumerate(MOVING_FEATURE_NAMES):
            X_moving[idx, col_i] = feat_vals[fname]
        for col_i, fname in enumerate(DOWN_OCC_FEATURE_NAMES):
            X_down_occ[idx, col_i] = feat_vals[fname]
        for fname, val in feat_vals.items():
            X_dense[idx, dense_col_idx[fname]] = val

    return LaneFeatureBundle(
        lane_ids=lane_ids,
        X_halted=X_halted,
        X_moving=X_moving,
        X_down_occ=X_down_occ,
        X_dense=X_dense,
        anchors={"halted": anchor_h, "moving": anchor_m, "down_occ": anchor_d},
        lower_bounds={"halted": lb_h, "moving": lb_m, "down_occ": lb_d},
        upper_bounds={"halted": ub_h, "moving": ub_m, "down_occ": ub_d},
        lane_lengths=lane_lengths,
    )

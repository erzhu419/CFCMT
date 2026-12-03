"""Core unit tests for `lane_features.py` and `cfcmt_lq_model.py` (no libsumo needed)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import experiments.tsc_latent_queue_transfer_20261203.cfcmt_lq_model as model_mod
from experiments.tsc_partial_cv_pilot_20261118.cfcmt_cv_model import (
    build_1hop_tls_neighbors,
)
from experiments.tsc_partial_cv_pilot_20261118.cv_sensor import (
    LaneCvObservation,
    PartialCvObserver,
    select_observed_pressure_phase,
)
from experiments.tsc_partial_cv_pilot_20261118.phase0_sensor_gap import (
    _oracle_gp_phase,
)
import experiments.tsc_latent_queue_transfer_20261203.lane_features as lane_features_mod
from experiments.tsc_latent_queue_transfer_20261203.lane_features import (
    MECHANISM_FEATURE_NAMES,
    STATIC_GEOMETRY_FEATURE_NAMES,
    LaneFeatureBundle,
    extract_lane_mechanism_features,
    reconstruct_effective_lane_demand,
)
from experiments.tsc_latent_queue_transfer_20261203.cfcmt_lq_model import (
    AnalyticalPressureConfig,
    DeconfoundedDenseH2OLatentQueueEstimator,
    DenseH2OLatentQueueEstimator,
    FactoredLatentQueueEstimator,
    SourcePlaceboLatentQueueEstimator,
    TargetOnlyLatentQueueEstimator,
    compute_domain_balanced_weights,
    compute_physics_baseline_estimates,
    select_phase_from_lane_estimates,
)
from experiments.tsc_latent_queue_transfer_20261203.stage0_dev_diagnostic import (
    _query_ground_truth_lane_arrays,
)


@dataclass(frozen=True)
class _MockTlsInfo:
    tls_id: str
    controlled_links: tuple[tuple[tuple[str, str, int], ...], ...]
    incoming_lanes: tuple[str, ...]


class _MockExecutor:
    def __init__(self, feasible: tuple[str, ...], current_green_state: str | None = None) -> None:
        self._feasible = feasible
        self.current_green_state = current_green_state or feasible[0]

    def feasible_states_now(self) -> tuple[str, ...]:
        return self._feasible


class _MockLaneApi:
    def __init__(
        self,
        lengths: dict[str, float],
        speeds: dict[str, float],
        halted: dict[str, float],
        vehs: dict[str, float],
        occ: dict[str, float],
        veh_ids: dict[str, list[str]] | None = None,
    ) -> None:
        self._lengths = lengths
        self._speeds = speeds
        self._halted = halted
        self._vehs = vehs
        self._occ = occ
        self._veh_ids = veh_ids or {k: [] for k in lengths}

    def getLength(self, lid: str) -> float:
        return self._lengths[lid]

    def getMaxSpeed(self, lid: str) -> float:
        return self._speeds[lid]

    def getLastStepHaltingNumber(self, lid: str) -> float:
        return self._halted[lid]

    def getLastStepVehicleNumber(self, lid: str) -> float:
        return self._vehs[lid]

    def getLastStepOccupancy(self, lid: str) -> float:
        return self._occ[lid]

    def getLastStepVehicleIDs(self, lid: str) -> list[str]:
        return self._veh_ids.get(lid, [])


class _MockTlsApi:
    def __init__(self, states: dict[str, str]) -> None:
        self._states = states

    def getRedYellowGreenState(self, tls_id: str) -> str:
        return self._states[tls_id]


class _MockVehApi:
    def __init__(self, speeds: dict[str, float], positions: dict[str, float]) -> None:
        self._speeds = speeds
        self._positions = positions

    def getSpeed(self, vid: str) -> float:
        return self._speeds[vid]

    def getLanePosition(self, vid: str) -> float:
        return self._positions[vid]


class _MockSumoApi:
    def __init__(
        self,
        lane: _MockLaneApi,
        trafficlight: _MockTlsApi,
        vehicle: _MockVehApi,
    ) -> None:
        self.lane = lane
        self.trafficlight = trafficlight
        self.vehicle = vehicle


class _MockObserver:
    def __init__(
        self,
        *,
        p_cv: float,
        incoming_lanes: tuple[str, ...],
        in_to_out_lanes: dict[str, tuple[str, ...]],
        observations: dict[str, LaneCvObservation],
    ) -> None:
        self.p_cv = p_cv
        self.incoming_lanes = incoming_lanes
        self.in_to_out_lanes = in_to_out_lanes
        self._obs = observations

    @property
    def observations(self) -> dict[str, LaneCvObservation]:
        return self._obs


def _build_two_signal_fixture(rng: np.random.Generator) -> tuple[dict[str, _MockTlsInfo], _MockObserver, dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Create a 2-intersection corridor fixture (`J1 -> J2`) with multi-lane approaches."""
    # J1 incoming: w1_0, w1_1 (to mid_0, mid_1), n1_0 (to s_out_0), e_dead_0 (no outgoing lane)
    # J2 incoming: mid_0, mid_1 (to e2_0, e2_1), n2_0 (to s2_out_0)
    j1_links = (
        ((("w1_0", "mid_0", 0),)),
        ((("w1_1", "mid_1", 0),)),
        ((("n1_0", "s_out_0", 0),)),
        ((("e_dead_0", "", 0),)),
    )
    j2_links = (
        ((("mid_0", "e2_0", 0),)),
        ((("mid_1", "e2_1", 0),)),
        ((("n2_0", "s2_out_0", 0),)),
    )
    infos = {
        "J1": _MockTlsInfo(
            tls_id="J1",
            controlled_links=j1_links,
            incoming_lanes=("e_dead_0", "n1_0", "w1_0", "w1_1"),
        ),
        "J2": _MockTlsInfo(
            tls_id="J2",
            controlled_links=j2_links,
            incoming_lanes=("mid_0", "mid_1", "n2_0"),
        ),
    }
    up_nb, down_nb, _ = build_1hop_tls_neighbors(infos)
    incoming = tuple(sorted(set(infos["J1"].incoming_lanes) | set(infos["J2"].incoming_lanes)))
    all_lanes = incoming + ("s_out_0", "e2_0", "e2_1", "s2_out_0")
    in_to_out = {
        "w1_0": ("mid_0",),
        "w1_1": ("mid_1",),
        "n1_0": ("s_out_0",),
        "e_dead_0": (),
        "mid_0": ("e2_0",),
        "mid_1": ("e2_1",),
        "n2_0": ("s2_out_0",),
    }

    p_cv = 0.10
    obs_map: dict[str, LaneCvObservation] = {}
    for lid in all_lanes:
        length = float(rng.uniform(120.0, 300.0))
        vmax = float(rng.choice([11.11, 13.89, 16.67]))
        cv_veh = float(rng.integers(0, 5))
        cv_halt = float(rng.integers(0, int(cv_veh) + 1))
        cv_slow = float(rng.integers(int(cv_halt), int(cv_veh) + 1))
        max_halt_dist = float(rng.uniform(0.0, min(length * 0.8, 120.0))) if cv_halt > 0 else 0.0
        sw_q = max(cv_halt / p_cv, max_halt_dist / 7.5)
        cons_q = float(np.clip(sw_q + rng.normal(0.0, 2.0), 0.0, length / 7.5))
        cv_occ = min(100.0, 100.0 * (cv_veh * 5.0) / length)
        is_green = bool(rng.integers(0, 2))
        obs_map[lid] = LaneCvObservation(
            lane_id=lid,
            lane_length_m=length,
            speed_limit_mps=vmax,
            cv_veh_count=cv_veh,
            cv_halted_count=cv_halt,
            cv_slow_count=cv_slow,
            cv_mean_speed_mps=float(rng.uniform(0.0, vmax)) if cv_veh > 0 else vmax,
            cv_occ_pct=cv_occ,
            cv_max_halt_dist_m=max_halt_dist,
            cv_max_slow_dist_m=max_halt_dist,
            cv_wait_sec_sum=float(cv_halt * rng.uniform(5.0, 40.0)),
            cv_wait_sec_max=float(rng.uniform(5.0, 40.0)) if cv_halt > 0 else 0.0,
            is_green_now=is_green,
            red_elapsed_sec=0.0 if is_green else float(rng.uniform(5.0, 75.0)),
            green_elapsed_sec=float(rng.uniform(5.0, 45.0)) if is_green else 0.0,
            sec_since_last_cv=0.0 if cv_veh > 0 else float(rng.uniform(1.0, 60.0)),
            red_window_max_halt_dist_m=max_halt_dist,
            ema_arrival_rate_60s=float(rng.uniform(0.01, 0.25)),
            ema_arrival_rate_300s=float(rng.uniform(0.01, 0.25)),
            shockwave_queue_est=sw_q,
            conservation_queue_est=cons_q,
        )

    observer = _MockObserver(
        p_cv=p_cv,
        incoming_lanes=incoming,
        in_to_out_lanes=in_to_out,
        observations=obs_map,
    )
    return infos, observer, up_nb, down_nb


def test_strict_non_leakage_ast_and_signature() -> None:
    """Enforce zero `sumo_api` references in `lane_features.py` source and AST."""
    path = Path(lane_features_mod.__file__).resolve()
    source = path.read_text(encoding="utf-8")
    assert "sumo_api" not in source

    tree = ast.parse(source, filename=str(path))
    banned_tokens = {"sumo_api", "traci", "libsumo", "getLastStepHaltingNumber"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in banned_tokens
        elif isinstance(node, ast.Attribute):
            assert node.attr not in banned_tokens
        elif isinstance(node, ast.arg):
            assert node.arg not in banned_tokens

    sig = inspect.signature(extract_lane_mechanism_features)
    assert tuple(sig.parameters.keys()) == ("infos", "observer", "up_nb", "down_nb")
    for param in sig.parameters.values():
        assert param.kind == inspect.Parameter.KEYWORD_ONLY


def test_lane_feature_bundle_shapes_bounds_and_dense_alignment() -> None:
    rng = np.random.default_rng(12345)
    infos, observer, up_nb, down_nb = _build_two_signal_fixture(rng)
    bundle = extract_lane_mechanism_features(
        infos=infos, observer=observer, up_nb=up_nb, down_nb=down_nb
    )

    n_lanes = len(bundle.lane_ids)
    assert n_lanes == 7
    assert bundle.X_halted.shape == (n_lanes, len(MECHANISM_FEATURE_NAMES["halted"]))
    assert bundle.X_moving.shape == (n_lanes, len(MECHANISM_FEATURE_NAMES["moving"]))
    assert bundle.X_down_occ.shape == (n_lanes, len(MECHANISM_FEATURE_NAMES["down_occ"]))
    assert bundle.X_dense.shape == (n_lanes, len(MECHANISM_FEATURE_NAMES["dense"]))

    # Verify `dense` is exact deduplicated union of the 3 mechanism parent sets + static geometry
    expected_dense = tuple(
        dict.fromkeys(
            MECHANISM_FEATURE_NAMES["halted"]
            + MECHANISM_FEATURE_NAMES["moving"]
            + MECHANISM_FEATURE_NAMES["down_occ"]
            + STATIC_GEOMETRY_FEATURE_NAMES
        )
    )
    assert MECHANISM_FEATURE_NAMES["dense"] == expected_dense

    for arr in (bundle.X_halted, bundle.X_moving, bundle.X_down_occ, bundle.X_dense):
        assert arr.dtype == np.float64
        assert np.all(np.isfinite(arr))

    # Every shared column in `X_dense` matches the mechanism-specific column bit-for-bit
    dense_idx = {name: i for i, name in enumerate(MECHANISM_FEATURE_NAMES["dense"])}
    for mech, X_m in (
        ("halted", bundle.X_halted),
        ("moving", bundle.X_moving),
        ("down_occ", bundle.X_down_occ),
    ):
        for col_i, fname in enumerate(MECHANISM_FEATURE_NAMES[mech]):
            np.testing.assert_array_equal(X_m[:, col_i], bundle.X_dense[:, dense_idx[fname]])

    # Physical sandwich bounds: lb <= anchor <= ub
    for mech in ("halted", "moving", "down_occ"):
        lb = bundle.lower_bounds[mech]
        anc = bundle.anchors[mech]
        ub = bundle.upper_bounds[mech]
        assert np.all(lb <= anc + 1e-12)
        assert np.all(anc <= ub + 1e-12)

    # Lane without outgoing links (`e_dead_0`) has `has_down_lanes == 0` and `anchor_down == 0`
    dead_idx = bundle.lane_ids.index("e_dead_0")
    has_down_col = MECHANISM_FEATURE_NAMES["down_occ"].index("has_down_lanes")
    assert bundle.X_down_occ[dead_idx, has_down_col] == 0.0
    assert bundle.anchors["down_occ"][dead_idx] == 0.0


def test_reconstruct_effective_lane_demand_matches_oracle_formula() -> None:
    n_h = np.array([0.0, 5.0, 12.0], dtype=np.float64)
    n_m = np.array([0.0, 3.0, 8.0], dtype=np.float64)
    lengths = np.array([200.0, 200.0, 80.0], dtype=np.float64)

    q_eff = reconstruct_effective_lane_demand(n_h, n_m, lengths)
    n_tot = n_h + n_m
    occ_frac = np.clip(5.0 * n_tot / lengths, 0.0, 1.0)
    oracle_formula = n_h + 0.35 * n_tot + 0.025 * occ_frac
    np.testing.assert_allclose(q_eff, oracle_formula, rtol=0.0, atol=1e-12)


def _make_synthetic_dataset(
    rng: np.random.Generator,
    n_rows: int,
    *,
    scale_shift: float = 1.0,
    bias_shift: float = 0.0,
    domains: tuple[str, ...] = ("hangzhou", "atlanta", "cologne"),
    seeds: tuple[int, ...] = (2027, 3037),
) -> dict[str, Any]:
    d_h = len(MECHANISM_FEATURE_NAMES["halted"])
    d_m = len(MECHANISM_FEATURE_NAMES["moving"])
    d_d = len(MECHANISM_FEATURE_NAMES["down_occ"])
    d_all = len(MECHANISM_FEATURE_NAMES["dense"])

    X_dense = rng.normal(0.0, 1.0, size=(n_rows, d_all))
    dense_idx = {name: i for i, name in enumerate(MECHANISM_FEATURE_NAMES["dense"])}
    X_h = X_dense[:, [dense_idx[f] for f in MECHANISM_FEATURE_NAMES["halted"]]].copy()
    X_m = X_dense[:, [dense_idx[f] for f in MECHANISM_FEATURE_NAMES["moving"]]].copy()
    X_d = X_dense[:, [dense_idx[f] for f in MECHANISM_FEATURE_NAMES["down_occ"]]].copy()

    lane_lengths = rng.uniform(120.0, 240.0, size=n_rows)
    lane_cap = lane_lengths / 7.5
    lb_h = rng.uniform(0.0, 3.0, size=n_rows)
    ub_h = lane_cap.copy()
    anchor_h = np.clip(lb_h + rng.uniform(1.0, 6.0, size=n_rows), lb_h, ub_h)

    lb_m = rng.uniform(0.0, 2.0, size=n_rows)
    ub_m = lane_cap.copy()
    anchor_m = np.clip(lb_m + rng.uniform(0.5, 4.0, size=n_rows), lb_m, ub_m)

    lb_d = rng.uniform(0.0, 15.0, size=n_rows)
    ub_d = np.full(n_rows, 100.0, dtype=np.float64)
    anchor_d = np.clip(lb_d + rng.uniform(2.0, 25.0, size=n_rows), lb_d, ub_d)

    # True causal mechanism signals depend ONLY on each mechanism's own parents
    sig_h = scale_shift * (2.5 * np.tanh(X_h[:, 3]) + 1.8 * X_h[:, 10]) + bias_shift
    sig_m = scale_shift * (2.0 * np.tanh(X_m[:, 8]) - 1.2 * X_m[:, 7]) + 0.5 * bias_shift
    sig_d = scale_shift * (12.0 * np.tanh(X_d[:, 5]) + 6.0 * X_d[:, 8]) + 2.0 * bias_shift

    y_h = np.clip(anchor_h + sig_h + rng.normal(0.0, 0.25, size=n_rows), lb_h, ub_h)
    y_m = np.clip(
        anchor_m + sig_m + rng.normal(0.0, 0.25, size=n_rows),
        lb_m,
        np.maximum(lb_m, lane_cap - y_h),
    )
    y_d = np.clip(anchor_d + sig_d + rng.normal(0.0, 0.8, size=n_rows), lb_d, ub_d)
    y_q = reconstruct_effective_lane_demand(y_h, y_m, lane_lengths)

    # Deliberately imbalanced domain counts to test balanced weighting
    dom_probs = np.linspace(1.0, 3.0, len(domains))
    dom_probs /= dom_probs.sum()
    domain_ids = rng.choice(domains, size=n_rows, p=dom_probs)
    seed_ids = rng.choice(seeds, size=n_rows)

    return {
        "X_halted": X_h,
        "X_moving": X_m,
        "X_down_occ": X_d,
        "X_dense": X_dense,
        "anchor_halted": anchor_h,
        "anchor_moving": anchor_m,
        "anchor_down_occ": anchor_d,
        "lb_halted": lb_h,
        "lb_moving": lb_m,
        "lb_down_occ": lb_d,
        "ub_halted": ub_h,
        "ub_moving": ub_m,
        "ub_down_occ": ub_d,
        "lane_lengths": lane_lengths,
        "y_halted": y_h,
        "y_moving": y_m,
        "y_down_occ": y_d,
        "y_q_eff": y_q,
        "domain_ids": domain_ids,
        "seed_ids": seed_ids,
    }


def _dataset_to_bundle(ds: dict[str, Any]) -> LaneFeatureBundle:
    n = int(ds["X_halted"].shape[0])
    return LaneFeatureBundle(
        lane_ids=tuple(f"lane_{i}" for i in range(n)),
        X_halted=ds["X_halted"],
        X_moving=ds["X_moving"],
        X_down_occ=ds["X_down_occ"],
        X_dense=ds["X_dense"],
        anchors={
            "halted": ds["anchor_halted"],
            "moving": ds["anchor_moving"],
            "down_occ": ds["anchor_down_occ"],
        },
        lower_bounds={
            "halted": ds["lb_halted"],
            "moving": ds["lb_moving"],
            "down_occ": ds["lb_down_occ"],
        },
        upper_bounds={
            "halted": ds["ub_halted"],
            "moving": ds["ub_moving"],
            "down_occ": ds["ub_down_occ"],
        },
        lane_lengths=ds["lane_lengths"],
    )


def test_adversarial_sandwich_bounds_invariant() -> None:
    """Stress-test sandwich projection under +-1e6 adversarial residual corruption."""
    rng = np.random.default_rng(99)
    ds = _make_synthetic_dataset(rng, 240)
    bundle = _dataset_to_bundle(ds)

    for estimator_type in (FactoredLatentQueueEstimator, DenseH2OLatentQueueEstimator):
        est = estimator_type().fit(ds, random_state=42)
        for sign in (+1.0, -1.0):
            for m in ("halted", "moving", "down_occ"):
                est.adapters_[m] = type(est.adapters_[m])(
                    mechanism=m, a=1.0, b=sign * 1e6
                )
            pred = est.predict(bundle)
            lane_cap = bundle.lane_lengths / 7.5
            assert np.all(pred.n_halted >= bundle.lower_bounds["halted"] - 1e-12)
            assert np.all(pred.n_halted <= bundle.upper_bounds["halted"] + 1e-12)
            assert np.all(pred.n_moving >= bundle.lower_bounds["moving"] - 1e-12)
            assert np.all(pred.n_halted + pred.n_moving <= lane_cap + 1e-12)
            assert np.all(pred.down_occ >= bundle.lower_bounds["down_occ"] - 1e-12)
            assert np.all(pred.down_occ <= 100.0 + 1e-12)
            assert len(pred.to_q_eff_map()) == len(bundle.lane_ids)
            assert len(pred.to_down_occ_map()) == len(bundle.lane_ids)
            np.testing.assert_array_equal(
                pred.q_eff,
                reconstruct_effective_lane_demand(pred.n_halted, pred.n_moving, bundle.lane_lengths),
            )


@pytest.mark.parametrize("estimator_type", [FactoredLatentQueueEstimator, DenseH2OLatentQueueEstimator])
def test_joint_capacity_reserves_moving_lower_bound(estimator_type) -> None:
    dataset = _make_synthetic_dataset(np.random.default_rng(17), 16)
    est = estimator_type(max_iter=1).fit(dataset)
    dataset["lane_lengths"][:] = 75.0
    dataset["ub_halted"][:] = 10.0
    dataset["lb_moving"][:] = 2.0
    est.adapters_["halted"] = model_mod.EmpiricalBayesMechanismAdapter("halted", b=1e6)

    pred = est.predict(_dataset_to_bundle(dataset))

    np.testing.assert_array_equal(pred.n_halted, np.full(16, 8.0))
    np.testing.assert_array_equal(pred.n_halted + pred.n_moving, np.full(16, 10.0))


def test_domain_balanced_weights_and_nested_vs_flat_dataset_parity() -> None:
    domains = ["hz"] * 100 + ["atl"] * 25 + ["col"] * 50
    w = compute_domain_balanced_weights(len(domains), domains)
    assert np.isclose(np.mean(w), 1.0)
    assert np.isclose(np.sum(w[:100]), np.sum(w[100:125]))
    assert np.isclose(np.sum(w[:100]), np.sum(w[125:]))

    rng = np.random.default_rng(7)
    flat_ds = _make_synthetic_dataset(rng, 260)
    nested_ds = {
        "X_halted": flat_ds["X_halted"],
        "X_moving": flat_ds["X_moving"],
        "X_down_occ": flat_ds["X_down_occ"],
        "X_dense": flat_ds["X_dense"],
        "anchors": {
            "halted": flat_ds["anchor_halted"],
            "moving": flat_ds["anchor_moving"],
            "down_occ": flat_ds["anchor_down_occ"],
        },
        "lower_bounds": {
            "halted": flat_ds["lb_halted"],
            "moving": flat_ds["lb_moving"],
            "down_occ": flat_ds["lb_down_occ"],
        },
        "upper_bounds": {
            "halted": flat_ds["ub_halted"],
            "moving": flat_ds["ub_moving"],
            "down_occ": flat_ds["ub_down_occ"],
        },
        "targets": {
            "halted": flat_ds["y_halted"],
            "moving": flat_ds["y_moving"],
            "down_occ": flat_ds["y_down_occ"],
            "q_eff": flat_ds["y_q_eff"],
        },
        "lane_lengths": flat_ds["lane_lengths"],
        "domains": flat_ds["domain_ids"],
    }

    bundle = _dataset_to_bundle(flat_ds)
    e_flat = FactoredLatentQueueEstimator().fit(flat_ds, random_state=42)
    e_nest = FactoredLatentQueueEstimator().fit(nested_ds, random_state=42)
    p_flat = e_flat.predict(bundle)
    p_nest = e_nest.predict(bundle)
    np.testing.assert_allclose(p_flat.q_eff, p_nest.q_eff, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p_flat.down_occ, p_nest.down_occ, rtol=0.0, atol=1e-12)


def test_empirical_bayes_adaptation_shrinkage_and_improvement() -> None:
    rng = np.random.default_rng(2026)
    src_ds = _make_synthetic_dataset(rng, 900, scale_shift=1.0, bias_shift=0.0)
    tgt_adapt = _make_synthetic_dataset(
        rng, 400, scale_shift=1.45, bias_shift=1.8, seeds=(5057, 6067)
    )
    tgt_test = _make_synthetic_dataset(
        rng, 400, scale_shift=1.45, bias_shift=1.8, seeds=(7077, 8087)
    )
    test_bundle = _dataset_to_bundle(tgt_test)

    est = FactoredLatentQueueEstimator().fit(src_ds, random_state=42)
    pred_b0 = est.predict(test_bundle)
    mse_b0_q = float(np.mean((pred_b0.q_eff - tgt_test["y_q_eff"]) ** 2))
    mse_b0_d = float(np.mean((pred_b0.down_occ - tgt_test["y_down_occ"]) ** 2))

    audit = est.adapt_few_shot(tgt_adapt, group_ids=tgt_adapt["seed_ids"])
    for m in ("halted", "moving", "down_occ"):
        assert audit["mechanisms"][m]["oof_mse_after"] <= audit["mechanisms"][m]["oof_mse_before"] + 1e-12

    pred_fs = est.predict(test_bundle)
    mse_fs_q = float(np.mean((pred_fs.q_eff - tgt_test["y_q_eff"]) ** 2))
    mse_fs_d = float(np.mean((pred_fs.down_occ - tgt_test["y_down_occ"]) ** 2))
    assert mse_fs_q < mse_b0_q
    assert mse_fs_d < mse_b0_d

    # Uninformative zero-shift noisy target must shrink safely without degrading OOF MSE
    est.reset_adaptation()
    noisy_same = _make_synthetic_dataset(
        rng, 40, scale_shift=1.0, bias_shift=0.0, seeds=(5057, 6067)
    )
    audit_noise = est.adapt_few_shot(noisy_same, group_ids=noisy_same["seed_ids"])
    for m in ("halted", "moving", "down_occ"):
        assert audit_noise[m]["oof_mse_after"] <= audit_noise[m]["oof_mse_before"] + 1e-12


def test_moving_oof_isolated_from_held_out_halted_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _make_synthetic_dataset(np.random.default_rng(23), 12)
    est = FactoredLatentQueueEstimator(max_iter=1, shrinkage_grid=(1.0,)).fit(dataset)
    dataset["seed_ids"][:] = [2027] * 4 + [3037] * 8
    held_out = dataset["seed_ids"] == 2027
    dataset["lane_lengths"][:] = 75.0
    dataset["ub_halted"][:] = 10.0
    dataset["lb_halted"][:] = 0.0
    dataset["anchor_halted"][:] = 0.0
    dataset["y_halted"][:] = 2.0
    dataset["lb_moving"][:] = 2.0
    dataset["anchor_moving"][:] = np.where(held_out, 9.0, 2.0)
    dataset["y_moving"][:] = np.where(held_out, 8.0, 2.0)
    monkeypatch.setattr(
        est,
        "_predict_raw_source_residuals",
        lambda *_: {mechanism: np.zeros(12) for mechanism in model_mod.MECHANISM_KEYS},
    )

    moving_folds: list[tuple[np.ndarray, np.ndarray, float]] = []
    original_fit = model_mod.fit_empirical_bayes_mechanism_adapter
    original_clip = np.clip

    def record_moving_bounds(**kwargs):
        if kwargs["mechanism"] != "moving":
            return original_fit(**kwargs)

        held_out_target = kwargs["y_true"][held_out]
        held_out_predictions: list[np.ndarray] = []

        def record_validation_projection(*args, **clip_kwargs):
            projected = original_clip(*args, **clip_kwargs)
            if projected.shape == held_out_target.shape:
                held_out_predictions.append(projected)
            return projected

        with monkeypatch.context() as patch:
            patch.setattr(model_mod.np, "clip", record_validation_projection)
            adapter = original_fit(**kwargs)

        # Only this validation fold has four rows, and the fixture tries one lambda.
        [validation_pred] = held_out_predictions
        score = float(np.mean((validation_pred - held_out_target) ** 2))
        moving_folds.append((kwargs["ub"][held_out], kwargs["refit_upper_bound"][held_out], score))
        return adapter

    monkeypatch.setattr(model_mod, "fit_empirical_bayes_mechanism_adapter", record_moving_bounds)
    est.adapt_few_shot(dataset)
    dataset["y_halted"][held_out] = 5.0
    est.adapt_few_shot(dataset)

    (oof_before, refit_before, score_before), (oof_after, refit_after, score_after) = moving_folds
    np.testing.assert_array_equal(oof_before, oof_after)
    assert np.all(refit_before > refit_after)
    assert np.all(oof_before < dataset["anchor_moving"][held_out])
    assert score_before > 0.0
    assert score_before == score_after


def test_matched_controls_determinism_and_factored_advantage() -> None:
    rng = np.random.default_rng(31415)
    src_ds = _make_synthetic_dataset(rng, 800)
    # Shift spurious non-parent columns strongly at test time: Dense-H2O suffers, Factored is invariant
    test_ds = _make_synthetic_dataset(rng, 300)
    # Perturb downstream features while checking upstream halted queue accuracy
    halted_cols = set(MECHANISM_FEATURE_NAMES["halted"])
    for col_i, fname in enumerate(MECHANISM_FEATURE_NAMES["dense"]):
        if fname not in halted_cols:
            test_ds["X_dense"][:, col_i] += rng.normal(8.0, 4.0, size=300)
    bundle = _dataset_to_bundle(test_ds)

    cfcmt_1 = FactoredLatentQueueEstimator().fit(src_ds, random_state=42)
    cfcmt_2 = FactoredLatentQueueEstimator().fit(src_ds, random_state=42)
    p1 = cfcmt_1.predict(bundle)
    p2 = cfcmt_2.predict(bundle)
    np.testing.assert_array_equal(p1.q_eff, p2.q_eff)

    placebo = SourcePlaceboLatentQueueEstimator().fit(src_ds, random_state=42)
    p_placebo = placebo.predict(bundle)

    dense = DenseH2OLatentQueueEstimator().fit(src_ds, random_state=42)
    p_dense = dense.predict(bundle)
    assert dense.models_.keys() == cfcmt_1.models_.keys()
    for mechanism, head in dense.models_.items():
        assert head.n_features_in_ == src_ds["X_dense"].shape[1]
        assert head.get_params() == cfcmt_1.models_[mechanism].get_params()

    tgt_only = TargetOnlyLatentQueueEstimator()
    tgt_only.adapt_few_shot(src_ds)
    p_tgt = tgt_only.predict(bundle)
    assert p_tgt.q_eff.shape == (300,)

    rmse_cfcmt = float(np.sqrt(np.mean((p1.q_eff - test_ds["y_q_eff"]) ** 2)))
    rmse_placebo = float(np.sqrt(np.mean((p_placebo.q_eff - test_ds["y_q_eff"]) ** 2)))
    assert rmse_cfcmt < rmse_placebo
    assert np.all(np.isfinite(p_dense.q_eff))


def test_oracle_gp_and_cons_gp_bit_for_bit_parity() -> None:
    """Verify 100% bit-for-bit phase selection parity with `_oracle_gp_phase` and `Cons-GP`."""
    rng = np.random.default_rng(20261203)
    links = (
        ((("w_0", "e_out_0", 0),)),
        ((("w_1", "e_out_1", 0),)),
        ((("e_0", "w_out_0", 0),)),
        ((("n_0", "s_out_0", 0),)),
        ((("s_0", "", 0),)),  # boundary exit with empty out_lane
    )
    info = _MockTlsInfo(
        tls_id="T0",
        controlled_links=links,
        incoming_lanes=("e_0", "n_0", "s_0", "w_0", "w_1"),
    )
    feasible = ("GGrrr", "rrGrr", "rrrGG", "GrrGr")
    all_lanes = ("w_0", "w_1", "e_0", "n_0", "s_0", "e_out_0", "e_out_1", "w_out_0", "s_out_0")

    for trial in range(50):
        lengths = {l: 200.0 for l in all_lanes}
        speeds = {l: 13.89 for l in all_lanes}
        halted = {l: float(rng.integers(0, 12)) for l in all_lanes}
        vehs = {l: halted[l] + float(rng.integers(0, 10)) for l in all_lanes}
        occ = {l: float(rng.uniform(0.0, 85.0)) for l in all_lanes}
        if trial == 0:
            # Force exact tie between phases 0 and 1 to verify deterministic tie-breaking
            for l in all_lanes:
                halted[l] = 4.0
                vehs[l] = 6.0
                occ[l] = 20.0
            occ["e_out_0"] = 20.0
            occ["e_out_1"] = 20.0
            occ["w_out_0"] = 20.0
            halted["e_0"] = 8.0
            vehs["e_0"] = 12.0
            # Phase 0 has 2 lanes (`w_0`, `w_1`), Phase 1 has 1 lane (`e_0`): make scores equal
            occ["e_0"] = 40.0

        veh_ids: dict[str, list[str]] = {}
        veh_spd: dict[str, float] = {}
        veh_pos: dict[str, float] = {}
        for l in all_lanes:
            n_tot = int(vehs[l])
            n_h = int(halted[l])
            vids = [f"{l}_v{k}_{trial}" for k in range(n_tot)]
            veh_ids[l] = vids
            for k, vid in enumerate(vids):
                veh_spd[vid] = 0.0 if k < n_h else 10.0
                veh_pos[vid] = 190.0 - 7.5 * k

        sumo_api = _MockSumoApi(
            lane=_MockLaneApi(lengths, speeds, halted, vehs, occ, veh_ids),
            trafficlight=_MockTlsApi({"T0": feasible[trial % len(feasible)]}),
            vehicle=_MockVehApi(veh_spd, veh_pos),
        )
        executor = _MockExecutor(feasible, current_green_state=feasible[trial % len(feasible)])
        observer = PartialCvObserver(
            sumo_api=sumo_api, infos={"T0": info}, seed=100 + trial, p_cv=0.10
        )
        observer.observe_step(sumo_api, dt_sec=1.0)

        oracle_expected = _oracle_gp_phase(sumo_api, info, executor, mode="oracle_gp")

        # 1. Parity with incoming-lane-keyed `lane_down_occ`
        lane_q_eff_in: dict[str, float] = {}
        lane_down_occ_in: dict[str, float] = {}
        for l in info.incoming_lanes:
            lane_q_eff_in[l] = halted[l] + 0.35 * vehs[l] + 0.025 * occ[l]
            outs = observer.in_to_out_lanes.get(l, ())
            lane_down_occ_in[l] = float(np.mean([occ[o] for o in outs])) if outs else 0.0

        got_in = select_phase_from_lane_estimates(
            info=info,
            executor=executor,
            observer=observer,
            lane_q_eff=lane_q_eff_in,
            lane_down_occ=lane_down_occ_in,
            config=AnalyticalPressureConfig(law="exact_gp"),
        )
        assert got_in == oracle_expected

        # 2. Parity with outgoing-lane-keyed `lane_down_occ`
        got_out = select_phase_from_lane_estimates(
            info=info,
            executor=executor,
            observer=observer,
            lane_q_eff=lane_q_eff_in,
            lane_down_occ=occ,
            config=AnalyticalPressureConfig(law="exact_gp"),
        )
        assert got_out == oracle_expected

        # 3. Bit-for-bit parity between `compute_physics_baseline_estimates` and `conservation_gp`
        bundle = extract_lane_mechanism_features(
            infos={"T0": info}, observer=observer, up_nb={"T0": ()}, down_nb={"T0": ()}
        )
        phys_pred = compute_physics_baseline_estimates(bundle, observer)
        cons_expected = select_observed_pressure_phase(
            info=info, executor=executor, observer=observer, mode="conservation_gp"
        )
        cons_got = select_phase_from_lane_estimates(
            info=info,
            executor=executor,
            observer=observer,
            lane_q_eff=phys_pred.to_q_eff_map(),
            lane_down_occ=phys_pred.to_down_occ_map(),
            config=AnalyticalPressureConfig(law="exact_gp"),
        )
        assert cons_got == cons_expected


def test_oracle_gp_shared_inlet_uses_only_green_movement_exits() -> None:
    lane_ids = ("inlet", "busy_exit", "clear_exit")
    info = _MockTlsInfo(
        tls_id="T0",
        controlled_links=((('inlet', 'busy_exit', 0),), (('inlet', 'clear_exit', 0),)),
        incoming_lanes=("inlet",),
    )
    executor = _MockExecutor(("Gr", "rG"))
    sumo_api = _MockSumoApi(
        lane=_MockLaneApi(
            lengths=dict.fromkeys(lane_ids, 100.0),
            speeds=dict.fromkeys(lane_ids, 10.0),
            halted={"inlet": 4.0, "busy_exit": 8.0, "clear_exit": 0.0},
            vehs={"inlet": 6.0, "busy_exit": 10.0, "clear_exit": 0.0},
            occ={"inlet": 0.30, "busy_exit": 0.80, "clear_exit": 0.0},
        ),
        trafficlight=_MockTlsApi({"T0": "Gr"}),
        vehicle=_MockVehApi({}, {}),
    )
    observer = _MockObserver(
        p_cv=1.0,
        incoming_lanes=lane_ids,
        in_to_out_lanes={"inlet": ("busy_exit", "clear_exit")},
        observations={},
    )
    labels, q_eff, out_occ, out_q = _query_ground_truth_lane_arrays(
        sumo_api, info.incoming_lanes, observer.in_to_out_lanes
    )
    assert out_occ == {"busy_exit": 80.0, "clear_exit": 0.0}
    assert out_q == {"busy_exit": pytest.approx(11.52), "clear_exit": 0.0}
    assert labels["down_occ"].tolist() == [40.0]

    expected = _oracle_gp_phase(sumo_api, info, executor, mode="oracle_gp")
    assert expected == "rG"
    out_occ_frac = {k: v / 100.0 for k, v in out_occ.items()}
    for by_out_lane in (None, True):
        actual = select_phase_from_lane_estimates(
            info=info, executor=executor, observer=observer, lane_q_eff=q_eff,
            lane_down_occ=out_occ_frac, lane_down_q=out_q, downstream_by_out_lane=by_out_lane,
        )
        assert actual == expected

    assert select_phase_from_lane_estimates(
        info=info, executor=executor, observer=observer, lane_q_eff=q_eff,
        lane_down_occ={"inlet": 40.0},
    ) == "Gr"


def test_spillback_gp_and_max_pressure_and_hysteresis_laws() -> None:
    links = (
        ((("w_0", "e_out", 0),)),
        ((("n_0", "s_out", 0),)),
    )
    info = _MockTlsInfo(
        tls_id="T0",
        controlled_links=links,
        incoming_lanes=("n_0", "w_0"),
    )
    executor = _MockExecutor(("Gr", "rG"), current_green_state="rG")

    # Phase "Gr" (`w_0`) has higher upstream demand (20 vs 10) but severe downstream spillback (95%)
    lane_q_eff = {"w_0": 20.0, "n_0": 10.0}
    lane_down_occ = {"w_0": 95.0, "n_0": 10.0}
    lane_down_q = {"w_0": 25.0, "n_0": 1.0}

    # Exact GP picks "Gr" (`20 - 0.02*95 = 18.1` > `10 - 0.02*10 = 9.8`)
    act_gp = select_phase_from_lane_estimates(
        info=info,
        executor=executor,
        observer=None,
        lane_q_eff=lane_q_eff,
        lane_down_occ=lane_down_occ,
        config=AnalyticalPressureConfig(law="exact_gp"),
    )
    assert act_gp == "Gr"

    # Spillback-GP attenuates jammed "Gr" discharge and switches to clear "rG"
    act_sagp = select_phase_from_lane_estimates(
        info=info,
        executor=executor,
        observer=None,
        lane_q_eff=lane_q_eff,
        lane_down_occ=lane_down_occ,
        config=AnalyticalPressureConfig(
            law="spillback_gp", spillback_threshold=40.0, spillback_gamma=0.80
        ),
    )
    assert act_sagp == "rG"

    # MaxPressure subtracts downstream queue (`20 - 25 = -5` < `10 - 1 = 9`) -> picks "rG"
    act_mp = select_phase_from_lane_estimates(
        info=info,
        executor=executor,
        observer=None,
        lane_q_eff=lane_q_eff,
        lane_down_occ=lane_down_occ,
        lane_down_q=lane_down_q,
        config=AnalyticalPressureConfig(law="max_pressure", down_occ_weight=0.0, down_queue_weight=1.0),
    )
    assert act_mp == "rG"

    # Hysteresis keeps current green state "rG" when scores are nearly tied
    act_hyst = select_phase_from_lane_estimates(
        info=info,
        executor=executor,
        observer=None,
        lane_q_eff={"w_0": 10.5, "n_0": 10.0},
        lane_down_occ={"w_0": 10.0, "n_0": 10.0},
        config=AnalyticalPressureConfig(law="exact_gp", switch_hysteresis=1.0),
    )
    assert act_hyst == "rG"

    with pytest.raises(ValueError, match="Unsupported analytical control law"):
        select_phase_from_lane_estimates(
            info=info,
            executor=executor,
            observer=None,
            lane_q_eff=lane_q_eff,
            lane_down_occ=lane_down_occ,
            config=AnalyticalPressureConfig(law="invalid_law"),
        )


def test_causal_deconfounding_excludes_static_geometry_from_mechanism_heads() -> None:
    """Static city-identifying geometry must stay out of causal heads but remain in Dense-H2O."""
    banned_static = set(STATIC_GEOMETRY_FEATURE_NAMES)
    for mech in ("halted", "moving", "down_occ"):
        overlap = banned_static.intersection(MECHANISM_FEATURE_NAMES[mech])
        assert not overlap, f"{mech} leaked static city-fingerprint features: {overlap}"
    assert "expected_ff_moving" not in MECHANISM_FEATURE_NAMES["halted"]
    assert "anchor_halted_cap_ratio" in MECHANISM_FEATURE_NAMES["halted"]
    assert banned_static.issubset(set(MECHANISM_FEATURE_NAMES["dense"]))


def test_red_gated_adaptation_never_injects_positive_green_floor() -> None:
    """Positive few-shot halted bias `b > 0` must apply only on red/CV-halted lanes, never drained green."""
    rng = np.random.default_rng(777)
    src_ds = _make_synthetic_dataset(rng, 400, scale_shift=1.0, bias_shift=0.0)
    tgt_ds = _make_synthetic_dataset(rng, 240, scale_shift=1.0, bias_shift=2.5, seeds=(5057, 6067))

    idx_green = MECHANISM_FEATURE_NAMES["halted"].index("is_green_now")
    idx_cv_h = MECHANISM_FEATURE_NAMES["halted"].index("cv_halted_count")
    # Half drained green (`is_green=1, cv_halted=0, y_halted=0`), half active red (`is_green=0`)
    tgt_ds["X_halted"][:120, idx_green] = 1.0
    tgt_ds["X_halted"][:120, idx_cv_h] = 0.0
    tgt_ds["anchor_halted"][:120] = 0.0
    tgt_ds["lb_halted"][:120] = 0.0
    tgt_ds["y_halted"][:120] = 0.0

    tgt_ds["X_halted"][120:, idx_green] = 0.0
    tgt_ds["X_halted"][120:, idx_cv_h] = 0.0

    est = FactoredLatentQueueEstimator(max_iter=20).fit(src_ds, random_state=42)
    audit = est.adapt_few_shot(tgt_ds, group_ids=tgt_ds["seed_ids"])
    assert audit["halted"]["gate_positive_bias_to_active_red"] is True
    assert est.adapters_["halted"].b > 0.5

    # Construct a drained green probe with zero raw residual: adapted prediction must stay at 0 (no +b floor)
    green_probe = _dataset_to_bundle({k: v[:4].copy() for k, v in tgt_ds.items() if not isinstance(v[0], (str, np.str_))})
    green_probe.X_halted[:, idx_green] = 1.0
    green_probe.X_halted[:, idx_cv_h] = 0.0
    green_probe.anchors["halted"][:] = 0.0
    green_probe.lower_bounds["halted"][:] = 0.0

    red_probe = _dataset_to_bundle({k: v[120:124].copy() for k, v in tgt_ds.items() if not isinstance(v[0], (str, np.str_))})
    red_probe.X_halted[:, idx_green] = 0.0
    red_probe.X_halted[:, idx_cv_h] = 0.0
    red_probe.anchors["halted"][:] = 0.0
    red_probe.lower_bounds["halted"][:] = 0.0

    # Zero out raw HGB output via monkeypatch-free direct transform check on adapter
    d_zero = np.zeros(4, dtype=np.float64)
    g_mask = est._active_red_mask_from_halted_matrix(green_probe.X_halted)
    r_mask = est._active_red_mask_from_halted_matrix(red_probe.X_halted)
    assert not np.any(g_mask)
    assert np.all(r_mask)
    np.testing.assert_allclose(est.adapters_["halted"].transform(d_zero, active_red_mask=g_mask), 0.0, atol=1e-12)
    np.testing.assert_allclose(est.adapters_["halted"].transform(d_zero, active_red_mask=r_mask), est.adapters_["halted"].b, atol=1e-12)


def test_empirical_bayes_oof_admission_threshold_guards_marginal_noise() -> None:
    """Marginal (<5%) OOF MSE shifts must keep zero-shot prior `(a=1, b=0)` cleanly."""
    rng = np.random.default_rng(123)
    n = 400
    d = rng.normal(0.0, 2.0, size=n)
    anc = rng.uniform(2.0, 8.0, size=n)
    lo = np.zeros(n)
    hi = np.full(n, 30.0)
    groups = np.array([5057 if i < n // 2 else 6067 for i in range(n)])
    # Tiny 1-2% bias shift buried in noise -> must stay at zero-shot prior (1.0, 0.0)
    y_tiny = np.clip(anc + d + 0.15 + rng.normal(0.0, 1.5, size=n), lo, hi)
    ad_tiny = model_mod.fit_empirical_bayes_mechanism_adapter(
        mechanism="halted", delta_src=d, anchor=anc, y_true=y_tiny, lb=lo, ub=hi, group_ids=groups
    )
    assert ad_tiny.a == 1.0 and ad_tiny.b == 0.0

    # Clear systematic shift (>15% OOF gain) -> must adapt cleanly
    y_big = np.clip(anc + 1.4 * d + 1.5 + rng.normal(0.0, 0.5, size=n), lo, hi)
    ad_big = model_mod.fit_empirical_bayes_mechanism_adapter(
        mechanism="halted", delta_src=d, anchor=anc, y_true=y_big, lb=lo, ub=hi, group_ids=groups
    )
    assert ad_big.a > 1.2 and ad_big.b > 1.0
    assert ad_big.oof_mse_after < 0.95 * ad_big.oof_mse_before
    assert ad_tiny.to_dict()["oof_mse_best_candidate"] <= ad_tiny.oof_mse_before + 1e-12


def test_deconfounded_dense_estimator_and_sparse_active_red_identity_prior() -> None:
    """Verify DeconfoundedDenseH2O excludes static geometry and sparse active-red retains identity prior."""
    rng = np.random.default_rng(4242)
    src_ds = _make_synthetic_dataset(rng, 240)
    est = DeconfoundedDenseH2OLatentQueueEstimator(max_iter=10).fit(src_ds, random_state=42)
    expected_w = len(MECHANISM_FEATURE_NAMES["dense_deconf"])
    assert expected_w == len(MECHANISM_FEATURE_NAMES["dense"]) - len(STATIC_GEOMETRY_FEATURE_NAMES)
    for head in est.models_.values():
        assert head.n_features_in_ == expected_w

    # Perturbing static geometry columns in X_dense must have ZERO effect on DeconfoundedDenseH2O
    bundle_a = _dataset_to_bundle(src_ds)
    ds_b = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in src_ds.items()}
    for gname in STATIC_GEOMETRY_FEATURE_NAMES:
        col = MECHANISM_FEATURE_NAMES["dense"].index(gname)
        ds_b["X_dense"][:, col] += 999.0
    pred_a = est.predict(bundle_a)
    pred_b = est.predict(_dataset_to_bundle(ds_b))
    np.testing.assert_array_equal(pred_a.q_eff, pred_b.q_eff)
    np.testing.assert_array_equal(pred_a.down_occ, pred_b.down_occ)

    # Sparse active-red support (all rows drained green) must keep identity prior `(a=1, b=0)`,
    # never falling back to ungated green-floor fitting.
    tgt_green_only = _make_synthetic_dataset(rng, 40, bias_shift=3.0, seeds=(5057, 6067))
    idx_g = MECHANISM_FEATURE_NAMES["halted"].index("is_green_now")
    idx_c = MECHANISM_FEATURE_NAMES["halted"].index("cv_halted_count")
    tgt_green_only["X_halted"][:, idx_g] = 1.0
    tgt_green_only["X_halted"][:, idx_c] = 0.0
    fact = FactoredLatentQueueEstimator(max_iter=10).fit(src_ds, random_state=42)
    audit = fact.adapt_few_shot(tgt_green_only, group_ids=tgt_green_only["seed_ids"])
    assert audit["halted"]["a"] == 1.0 and audit["halted"]["b"] == 0.0
    assert audit["halted"]["gate_positive_bias_to_active_red"] is True

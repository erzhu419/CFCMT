"""CFCMT-LQ: Causal-Factored Cross-City Latent Queue & Spillback Transfer Model.

Implements:
1. `FactoredLatentQueueEstimator` (CFCMT-LQ): three causal-parent residual HGB heads
   (`halted`, `moving`, `down_occ`) with domain-balanced source weighting, Empirical-Bayes
   2-fold OOF few-shot calibration, and deterministic physical sandwich projection.
2. Matched ablation controls (`DenseH2OLatentQueueEstimator`,
   `TargetOnlyLatentQueueEstimator`, `SourcePlaceboLatentQueueEstimator`).
3. Universal analytical control laws (`exact_gp`, `spillback_gp`, `max_pressure`) with
   bit-for-bit `Oracle-GP` and `Cons-GP` parity under `exact_gp`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.tsc_latent_queue_transfer_20261203.lane_features import (
    JAM_SPACING_M,
    LaneFeatureBundle,
    reconstruct_effective_lane_demand,
)

GREEN_CHARS = frozenset("Gg")
MECHANISM_KEYS: tuple[str, ...] = ("halted", "moving", "down_occ")
DEFAULT_SHRINKAGE_GRID: tuple[float, ...] = (
    1e6,
    1e4,
    1e3,
    300.0,
    100.0,
    30.0,
    10.0,
    3.0,
)


@dataclass(frozen=True)
class LaneStatePrediction:
    """Sandwiched lane-level physical state estimates and reconstructed effective demand."""

    n_halted: np.ndarray
    n_moving: np.ndarray
    down_occ: np.ndarray
    q_eff: np.ndarray
    lane_ids: tuple[str, ...] = ()

    def to_q_eff_map(self) -> dict[str, float]:
        return {
            str(lid): float(val)
            for lid, val in zip(self.lane_ids, np.asarray(self.q_eff, dtype=np.float64))
        }

    def to_down_occ_map(self) -> dict[str, float]:
        return {
            str(lid): float(val)
            for lid, val in zip(
                self.lane_ids, np.asarray(self.down_occ, dtype=np.float64)
            )
        }


@dataclass(frozen=True)
class EmpiricalBayesMechanismAdapter:
    """Ridge-shrunk affine residual adapter `delta_cal = a * delta_src + b` around `(1, 0)`."""

    mechanism: str
    a: float = 1.0
    b: float = 0.0
    shrinkage_lambda: float = 1e6
    oof_mse_before: float = 0.0
    oof_mse_after: float = 0.0

    def transform(self, delta_src: np.ndarray) -> np.ndarray:
        return self.a * np.asarray(delta_src, dtype=np.float64) + self.b

    def to_dict(self) -> dict[str, float | str]:
        return {
            "mechanism": self.mechanism,
            "a": float(self.a),
            "b": float(self.b),
            "lambda": float(self.shrinkage_lambda),
            "a_m": float(self.a),
            "b_m": float(self.b),
            "lambda_m": float(self.shrinkage_lambda),
            "oof_mse_before": float(self.oof_mse_before),
            "oof_mse_after": float(self.oof_mse_after),
        }


def _solve_ridge_affine_around_identity(
    delta_src: np.ndarray,
    target_residual: np.ndarray,
    lam: float,
) -> tuple[float, float]:
    """Minimize `sum((a*d + b - r)^2) + lam*((a - 1)^2 + b^2)` with `a >= 0` safeguard."""
    d = np.asarray(delta_src, dtype=np.float64).ravel()
    r = np.asarray(target_residual, dtype=np.float64).ravel()
    n = float(d.size)
    lam_f = max(float(lam), 1e-9)
    if n == 0.0:
        return 1.0, 0.0

    r_diff = r - d
    s_dd = float(np.dot(d, d))
    s_d = float(np.sum(d))
    s_dr = float(np.dot(d, r_diff))
    s_r = float(np.sum(r_diff))

    mat = np.array(
        [[s_dd + lam_f, s_d], [s_d, n + lam_f]],
        dtype=np.float64,
    )
    rhs = np.array([s_dr, s_r], dtype=np.float64)
    a_tilde, b = np.linalg.solve(mat, rhs)
    a = 1.0 + float(a_tilde)
    if a < 0.0:
        a = 0.0
        b = float(np.sum(r)) / (n + lam_f)
    return float(a), float(b)


def _build_two_fold_masks(
    n_samples: int,
    group_ids: Sequence[Any] | np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct deterministic 2-fold (train_mask, val_mask) splits by group/seed or index."""
    if n_samples < 2:
        return []

    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        if g_arr.shape[0] != n_samples:
            raise ValueError(
                f"group_ids length ({g_arr.shape[0]}) != n_samples ({n_samples})"
            )
        # Preserve deterministic sort order across strings/ints
        uniq = sorted({g.item() if hasattr(g, "item") else g for g in g_arr}, key=str)
        if len(uniq) >= 2:
            fold0_groups = set(uniq[0::2])
            val0 = np.array(
                [
                    (g.item() if hasattr(g, "item") else g) in fold0_groups
                    for g in g_arr
                ],
                dtype=bool,
            )
            val1 = ~val0
            if np.any(val0) and np.any(val1):
                return [(~val0, val0), (~val1, val1)]

    mid = n_samples // 2
    val0 = np.zeros(n_samples, dtype=bool)
    val0[:mid] = True
    val1 = ~val0
    return [(~val0, val0), (~val1, val1)]


def fit_empirical_bayes_mechanism_adapter(
    *,
    mechanism: str,
    delta_src: np.ndarray,
    anchor: np.ndarray,
    y_true: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    group_ids: Sequence[Any] | np.ndarray | None = None,
    shrinkage_grid: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
) -> EmpiricalBayesMechanismAdapter:
    """Select shrinkage `lambda` via 2-fold OOF sandwiched MSE and refit on full target sample."""
    d = np.asarray(delta_src, dtype=np.float64).ravel()
    anc = np.asarray(anchor, dtype=np.float64).ravel()
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lb, dtype=np.float64).ravel()
    hi = np.maximum(np.asarray(ub, dtype=np.float64).ravel(), lo)

    n = d.size
    if n == 0:
        return EmpiricalBayesMechanismAdapter(mechanism=mechanism)

    pred_zero = np.clip(anc + d, lo, hi)
    mse_before = float(np.mean((pred_zero - y) ** 2))

    folds = _build_two_fold_masks(n, group_ids)
    if not folds:
        return EmpiricalBayesMechanismAdapter(
            mechanism=mechanism,
            a=1.0,
            b=0.0,
            shrinkage_lambda=float(shrinkage_grid[0]),
            oof_mse_before=mse_before,
            oof_mse_after=mse_before,
        )

    r_target = y - anc
    best_lam = float(shrinkage_grid[0])
    best_oof_mse = mse_before

    for lam in shrinkage_grid:
        oof_pred = np.empty(n, dtype=np.float64)
        for tr_mask, va_mask in folds:
            a_f, b_f = _solve_ridge_affine_around_identity(
                d[tr_mask], r_target[tr_mask], float(lam)
            )
            oof_pred[va_mask] = np.clip(
                anc[va_mask] + a_f * d[va_mask] + b_f,
                lo[va_mask],
                hi[va_mask],
            )
        oof_mse = float(np.mean((oof_pred - y) ** 2))
        if oof_mse < best_oof_mse - 1e-12:
            best_oof_mse = oof_mse
            best_lam = float(lam)

    if best_oof_mse >= mse_before - 1e-12:
        return EmpiricalBayesMechanismAdapter(
            mechanism=mechanism,
            a=1.0,
            b=0.0,
            shrinkage_lambda=float(shrinkage_grid[0]),
            oof_mse_before=mse_before,
            oof_mse_after=mse_before,
        )

    a_full, b_full = _solve_ridge_affine_around_identity(d, r_target, best_lam)
    return EmpiricalBayesMechanismAdapter(
        mechanism=mechanism,
        a=a_full,
        b=b_full,
        shrinkage_lambda=best_lam,
        oof_mse_before=mse_before,
        oof_mse_after=best_oof_mse,
    )


def compute_domain_balanced_weights(
    n_samples: int,
    sample_domains: Sequence[Any] | np.ndarray | None,
) -> np.ndarray:
    """Give every source domain equal total weight (`mean(weights) == 1.0`)."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    if sample_domains is None:
        return np.ones(n_samples, dtype=np.float64)

    dom_arr = np.asarray([str(d) for d in sample_domains], dtype=object)
    if dom_arr.shape[0] != n_samples:
        raise ValueError(
            f"sample_domains length ({dom_arr.shape[0]}) != n_samples ({n_samples})"
        )
    uniq, inv, counts = np.unique(dom_arr, return_inverse=True, return_counts=True)
    n_dom = max(len(uniq), 1)
    per_domain_row_weight = float(n_samples) / (float(n_dom) * counts.astype(np.float64))
    return per_domain_row_weight[inv]


def _extract_array_field(
    dataset: Mapping[str, Any],
    flat_keys: Sequence[str],
    nested_outer_keys: Sequence[str],
    nested_inner_key: str,
    *,
    required: bool = True,
    default: np.ndarray | None = None,
) -> np.ndarray | None:
    for fk in flat_keys:
        if fk in dataset and dataset[fk] is not None:
            return np.asarray(dataset[fk], dtype=np.float64)
    for ok in nested_outer_keys:
        sub = dataset.get(ok)
        if isinstance(sub, Mapping) and nested_inner_key in sub and sub[nested_inner_key] is not None:
            return np.asarray(sub[nested_inner_key], dtype=np.float64)
    if required:
        raise KeyError(
            f"Dataset missing required field {flat_keys[0]!r} (or {nested_outer_keys}['{nested_inner_key}'])"
        )
    return default


def _unpack_supervised_dataset(
    dataset: Mapping[str, Any],
    *,
    need_mechanisms: bool = True,
    need_dense: bool = False,
) -> dict[str, Any]:
    """Normalize flat `.npz` or nested dict datasets into a canonical dictionary."""
    out: dict[str, Any] = {}
    n_rows: int | None = None

    if need_mechanisms:
        out["X_halted"] = np.asarray(dataset["X_halted"], dtype=np.float64)
        out["X_moving"] = np.asarray(dataset["X_moving"], dtype=np.float64)
        out["X_down_occ"] = np.asarray(dataset["X_down_occ"], dtype=np.float64)
        n_rows = int(out["X_halted"].shape[0])

    if need_dense:
        out["X_dense"] = np.asarray(dataset["X_dense"], dtype=np.float64)
        if n_rows is None:
            n_rows = int(out["X_dense"].shape[0])

    for m in MECHANISM_KEYS:
        out[f"anchor_{m}"] = _extract_array_field(
            dataset, (f"anchor_{m}",), ("anchors",), m, required=True
        ).ravel()
        out[f"y_{m}"] = _extract_array_field(
            dataset, (f"y_{m}",), ("targets", "y"), m, required=True
        ).ravel()
        if n_rows is None:
            n_rows = int(out[f"y_{m}"].shape[0])

        lb_val = _extract_array_field(
            dataset,
            (f"lb_{m}", f"lower_bound_{m}"),
            ("lower_bounds",),
            m,
            required=False,
            default=np.zeros(n_rows, dtype=np.float64),
        )
        default_ub = (
            np.full(n_rows, 100.0, dtype=np.float64)
            if m == "down_occ"
            else np.full(n_rows, 1e6, dtype=np.float64)
        )
        ub_val = _extract_array_field(
            dataset,
            (f"ub_{m}", f"upper_bound_{m}"),
            ("upper_bounds",),
            m,
            required=False,
            default=default_ub,
        )
        out[f"lb_{m}"] = lb_val.ravel()
        out[f"ub_{m}"] = ub_val.ravel()

    assert n_rows is not None
    if "lane_lengths" in dataset and dataset["lane_lengths"] is not None:
        out["lane_lengths"] = np.asarray(
            dataset["lane_lengths"], dtype=np.float64
        ).ravel()
    else:
        out["lane_lengths"] = np.maximum(out["ub_halted"] * JAM_SPACING_M, 5.0)

    y_q_eff = _extract_array_field(
        dataset,
        ("y_q_eff",),
        ("targets", "y"),
        "q_eff",
        required=False,
        default=None,
    )
    if y_q_eff is not None:
        out["y_q_eff"] = y_q_eff.ravel()
    else:
        out["y_q_eff"] = reconstruct_effective_lane_demand(
            out["y_halted"], out["y_moving"], out["lane_lengths"]
        )

    domains = None
    for dk in ("domain_ids", "domains", "sample_domains"):
        if dk in dataset and dataset[dk] is not None:
            domains = dataset[dk]
            break
    out["domains"] = domains

    groups = None
    for gk in ("group_ids", "seed_ids", "seeds"):
        if gk in dataset and dataset[gk] is not None:
            groups = dataset[gk]
            break
    out["groups"] = groups
    out["n_rows"] = n_rows
    return out


def _make_hgb_regressor(
    *,
    max_iter: int = 150,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 40,
    l2_regularization: float = 10.0,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=int(max_iter),
        learning_rate=float(learning_rate),
        max_leaf_nodes=int(max_leaf_nodes),
        min_samples_leaf=int(min_samples_leaf),
        l2_regularization=float(l2_regularization),
        random_state=int(random_state),
    )


class FactoredLatentQueueEstimator:
    """CFCMT-LQ: Causal-factored residual mechanism estimator + sandwich projection."""

    def __init__(
        self,
        *,
        max_iter: int = 150,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 40,
        l2_regularization: float = 10.0,
        shrinkage_grid: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
    ) -> None:
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.shrinkage_grid = tuple(float(x) for x in shrinkage_grid)

        self.models_: dict[str, HistGradientBoostingRegressor] = {}
        self.adapters_: dict[str, EmpiricalBayesMechanismAdapter] = {}
        self.is_fitted_: bool = False

    def _fit_from_unpacked(
        self,
        data: Mapping[str, Any],
        *,
        weights: np.ndarray,
        residuals: Mapping[str, np.ndarray],
        random_state: int,
    ) -> FactoredLatentQueueEstimator:
        seed_offsets = {"halted": 0, "moving": 101, "down_occ": 202}
        self.models_ = {}
        for m in MECHANISM_KEYS:
            reg = _make_hgb_regressor(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                random_state=int(random_state) + seed_offsets[m],
            )
            reg.fit(data[f"X_{m}"], residuals[m], sample_weight=weights)
            self.models_[m] = reg

        self.adapters_ = {
            m: EmpiricalBayesMechanismAdapter(mechanism=m) for m in MECHANISM_KEYS
        }
        self.is_fitted_ = True
        return self

    def fit(
        self,
        dataset: Mapping[str, Any],
        *,
        sample_domains: Sequence[str] | None = None,
        random_state: int = 42,
    ) -> FactoredLatentQueueEstimator:
        data = _unpack_supervised_dataset(
            dataset, need_mechanisms=True, need_dense=False
        )
        domains = sample_domains if sample_domains is not None else data["domains"]
        weights = compute_domain_balanced_weights(data["n_rows"], domains)
        residuals = {
            m: data[f"y_{m}"] - data[f"anchor_{m}"] for m in MECHANISM_KEYS
        }
        return self._fit_from_unpacked(
            data, weights=weights, residuals=residuals, random_state=random_state
        )

    def reset_adaptation(self) -> None:
        self.adapters_ = {
            m: EmpiricalBayesMechanismAdapter(mechanism=m) for m in MECHANISM_KEYS
        }

    def _predict_raw_source_residuals(
        self,
        X_halted: np.ndarray,
        X_moving: np.ndarray,
        X_down_occ: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Estimator must be fit() before calling predict().")
        n_rows = int(X_halted.shape[0])
        if n_rows == 0:
            return {m: np.zeros(0, dtype=np.float64) for m in MECHANISM_KEYS}
        return {
            "halted": np.asarray(
                self.models_["halted"].predict(X_halted), dtype=np.float64
            ),
            "moving": np.asarray(
                self.models_["moving"].predict(X_moving), dtype=np.float64
            ),
            "down_occ": np.asarray(
                self.models_["down_occ"].predict(X_down_occ), dtype=np.float64
            ),
        }

    def predict(self, bundle: LaneFeatureBundle) -> LaneStatePrediction:
        raw_res = self._predict_raw_source_residuals(
            bundle.X_halted, bundle.X_moving, bundle.X_down_occ
        )
        cal_res = {
            m: (
                self.adapters_[m].transform(raw_res[m])
                if m in self.adapters_
                else raw_res[m]
            )
            for m in MECHANISM_KEYS
        }

        lb_h = np.asarray(bundle.lower_bounds["halted"], dtype=np.float64)
        ub_h = np.maximum(
            np.asarray(bundle.upper_bounds["halted"], dtype=np.float64), lb_h
        )
        anc_h = np.asarray(bundle.anchors["halted"], dtype=np.float64)
        n_halted = np.clip(anc_h + cal_res["halted"], lb_h, ub_h)

        lane_lengths = np.maximum(
            np.asarray(bundle.lane_lengths, dtype=np.float64), 5.0
        )
        lane_cap = lane_lengths / JAM_SPACING_M
        lb_m = np.asarray(bundle.lower_bounds["moving"], dtype=np.float64)
        ub_m_coupled = np.maximum(lb_m, lane_cap - n_halted)
        anc_m = np.asarray(bundle.anchors["moving"], dtype=np.float64)
        n_moving = np.clip(anc_m + cal_res["moving"], lb_m, ub_m_coupled)

        lb_d = np.clip(
            np.asarray(bundle.lower_bounds["down_occ"], dtype=np.float64), 0.0, 100.0
        )
        ub_d = np.maximum(
            np.asarray(bundle.upper_bounds["down_occ"], dtype=np.float64), lb_d
        )
        ub_d = np.minimum(ub_d, 100.0)
        lb_d = np.minimum(lb_d, ub_d)
        anc_d = np.asarray(bundle.anchors["down_occ"], dtype=np.float64)
        down_occ = np.clip(anc_d + cal_res["down_occ"], lb_d, ub_d)

        q_eff = reconstruct_effective_lane_demand(n_halted, n_moving, lane_lengths)
        return LaneStatePrediction(
            n_halted=n_halted,
            n_moving=n_moving,
            down_occ=down_occ,
            q_eff=q_eff,
            lane_ids=tuple(bundle.lane_ids),
        )

    def adapt_few_shot(
        self,
        target_dataset: Mapping[str, Any],
        *,
        group_ids: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Fit Empirical-Bayes affine adapters per causal mechanism via 2-fold OOF."""
        if not self.is_fitted_:
            raise RuntimeError(
                "FactoredLatentQueueEstimator must be fit() on source data before adapt_few_shot()."
            )
        data = _unpack_supervised_dataset(
            target_dataset, need_mechanisms=True, need_dense=False
        )
        groups = group_ids if group_ids is not None else data["groups"]
        raw_res = self._predict_raw_source_residuals(
            data["X_halted"], data["X_moving"], data["X_down_occ"]
        )

        # 1. Halted queue mechanism
        lb_h = data["lb_halted"]
        ub_h = np.maximum(data["ub_halted"], lb_h)
        adapter_h = fit_empirical_bayes_mechanism_adapter(
            mechanism="halted",
            delta_src=raw_res["halted"],
            anchor=data["anchor_halted"],
            y_true=data["y_halted"],
            lb=lb_h,
            ub=ub_h,
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
        )
        n_halted_cal = np.clip(
            data["anchor_halted"] + adapter_h.transform(raw_res["halted"]),
            lb_h,
            ub_h,
        )

        # 2. Moving demand mechanism (coupled upper bound `max(lb_m, lane_cap - n_halted)`)
        lane_cap = np.maximum(data["lane_lengths"], 5.0) / JAM_SPACING_M
        lb_m = data["lb_moving"]
        ub_m = np.maximum(lb_m, lane_cap - n_halted_cal)
        adapter_m = fit_empirical_bayes_mechanism_adapter(
            mechanism="moving",
            delta_src=raw_res["moving"],
            anchor=data["anchor_moving"],
            y_true=data["y_moving"],
            lb=lb_m,
            ub=ub_m,
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
        )

        # 3. Downstream occupancy mechanism
        lb_d = np.clip(data["lb_down_occ"], 0.0, 100.0)
        ub_d = np.full_like(lb_d, 100.0)
        adapter_d = fit_empirical_bayes_mechanism_adapter(
            mechanism="down_occ",
            delta_src=raw_res["down_occ"],
            anchor=data["anchor_down_occ"],
            y_true=data["y_down_occ"],
            lb=lb_d,
            ub=ub_d,
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
        )

        self.adapters_ = {
            "halted": adapter_h,
            "moving": adapter_m,
            "down_occ": adapter_d,
        }
        mech_dict = {m: self.adapters_[m].to_dict() for m in MECHANISM_KEYS}
        return {
            "n_samples": int(data["n_rows"]),
            "mechanisms": mech_dict,
            **mech_dict,
        }


class DenseH2OLatentQueueEstimator:
    """Matched monolithic non-factored baseline (`Dense-H2O-LQ`) on `X_dense`."""

    def __init__(
        self,
        *,
        max_iter: int = 150,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 40,
        l2_regularization: float = 10.0,
        shrinkage_grid: Sequence[float] = DEFAULT_SHRINKAGE_GRID,
    ) -> None:
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.shrinkage_grid = tuple(float(x) for x in shrinkage_grid)

        self.q_eff_model_: HistGradientBoostingRegressor | None = None
        self.down_occ_model_: HistGradientBoostingRegressor | None = None
        self.adapters_: dict[str, EmpiricalBayesMechanismAdapter] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        dataset: Mapping[str, Any],
        *,
        sample_domains: Sequence[str] | None = None,
        random_state: int = 42,
    ) -> DenseH2OLatentQueueEstimator:
        data = _unpack_supervised_dataset(
            dataset, need_mechanisms=False, need_dense=True
        )
        domains = sample_domains if sample_domains is not None else data["domains"]
        weights = compute_domain_balanced_weights(data["n_rows"], domains)

        anchor_q_eff = reconstruct_effective_lane_demand(
            data["anchor_halted"], data["anchor_moving"], data["lane_lengths"]
        )
        res_q_eff = data["y_q_eff"] - anchor_q_eff
        res_down = data["y_down_occ"] - data["anchor_down_occ"]

        self.q_eff_model_ = _make_hgb_regressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=int(random_state),
        )
        self.q_eff_model_.fit(data["X_dense"], res_q_eff, sample_weight=weights)

        self.down_occ_model_ = _make_hgb_regressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=int(random_state) + 202,
        )
        self.down_occ_model_.fit(data["X_dense"], res_down, sample_weight=weights)

        self.adapters_ = {
            "q_eff": EmpiricalBayesMechanismAdapter(mechanism="q_eff"),
            "down_occ": EmpiricalBayesMechanismAdapter(mechanism="down_occ"),
        }
        self.is_fitted_ = True
        return self

    def predict(self, bundle: LaneFeatureBundle) -> LaneStatePrediction:
        if not self.is_fitted_ or self.q_eff_model_ is None or self.down_occ_model_ is None:
            raise RuntimeError("DenseH2OLatentQueueEstimator must be fit() before predict().")

        n_lanes = int(bundle.X_dense.shape[0])
        if n_lanes == 0:
            z = np.zeros(0, dtype=np.float64)
            return LaneStatePrediction(z, z, z, z, lane_ids=())

        lane_lengths = np.maximum(
            np.asarray(bundle.lane_lengths, dtype=np.float64), 5.0
        )
        lane_cap = lane_lengths / JAM_SPACING_M

        lb_h = np.asarray(bundle.lower_bounds["halted"], dtype=np.float64)
        ub_h = np.maximum(
            np.asarray(bundle.upper_bounds["halted"], dtype=np.float64), lb_h
        )
        anc_h = np.clip(
            np.asarray(bundle.anchors["halted"], dtype=np.float64), lb_h, ub_h
        )

        lb_m = np.asarray(bundle.lower_bounds["moving"], dtype=np.float64)
        ub_m_at_anc = np.maximum(lb_m, lane_cap - anc_h)
        anc_m = np.clip(
            np.asarray(bundle.anchors["moving"], dtype=np.float64), lb_m, ub_m_at_anc
        )

        anchor_q_eff = reconstruct_effective_lane_demand(anc_h, anc_m, lane_lengths)
        lb_q_eff = reconstruct_effective_lane_demand(lb_h, lb_m, lane_lengths)
        ub_q_eff = np.maximum(
            lb_q_eff,
            reconstruct_effective_lane_demand(
                ub_h, np.maximum(lb_m, lane_cap - ub_h), lane_lengths
            ),
        )

        raw_dq = np.asarray(self.q_eff_model_.predict(bundle.X_dense), dtype=np.float64)
        cal_dq = self.adapters_["q_eff"].transform(raw_dq)
        q_eff = np.clip(anchor_q_eff + cal_dq, lb_q_eff, ub_q_eff)

        lb_d = np.clip(
            np.asarray(bundle.lower_bounds["down_occ"], dtype=np.float64), 0.0, 100.0
        )
        ub_d = np.full_like(lb_d, 100.0)
        anc_d = np.asarray(bundle.anchors["down_occ"], dtype=np.float64)
        raw_dd = np.asarray(
            self.down_occ_model_.predict(bundle.X_dense), dtype=np.float64
        )
        cal_dd = self.adapters_["down_occ"].transform(raw_dd)
        down_occ = np.clip(anc_d + cal_dd, lb_d, ub_d)

        # Provide sandwiched component estimates consistent with anchors
        delta_h_approx = (q_eff - anchor_q_eff) / 1.35
        n_halted = np.clip(anc_h + delta_h_approx, lb_h, ub_h)
        n_moving = np.clip(anc_m, lb_m, np.maximum(lb_m, lane_cap - n_halted))

        return LaneStatePrediction(
            n_halted=n_halted,
            n_moving=n_moving,
            down_occ=down_occ,
            q_eff=q_eff,
            lane_ids=tuple(bundle.lane_ids),
        )

    def adapt_few_shot(
        self,
        target_dataset: Mapping[str, Any],
        *,
        group_ids: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        if not self.is_fitted_ or self.q_eff_model_ is None or self.down_occ_model_ is None:
            raise RuntimeError(
                "DenseH2OLatentQueueEstimator must be fit() before adapt_few_shot()."
            )
        data = _unpack_supervised_dataset(
            target_dataset, need_mechanisms=False, need_dense=True
        )
        groups = group_ids if group_ids is not None else data["groups"]
        lane_lengths = np.maximum(data["lane_lengths"], 5.0)
        lane_cap = lane_lengths / JAM_SPACING_M
        lb_h = data["lb_halted"]
        ub_h = np.maximum(data["ub_halted"], lb_h)
        lb_m = data["lb_moving"]

        anchor_q_eff = reconstruct_effective_lane_demand(
            data["anchor_halted"], data["anchor_moving"], lane_lengths
        )
        lb_q_eff = reconstruct_effective_lane_demand(lb_h, lb_m, lane_lengths)
        ub_q_eff = np.maximum(
            lb_q_eff,
            reconstruct_effective_lane_demand(
                ub_h, np.maximum(lb_m, lane_cap - ub_h), lane_lengths
            ),
        )
        raw_dq = np.asarray(
            self.q_eff_model_.predict(data["X_dense"]), dtype=np.float64
        )
        adapter_q = fit_empirical_bayes_mechanism_adapter(
            mechanism="q_eff",
            delta_src=raw_dq,
            anchor=anchor_q_eff,
            y_true=data["y_q_eff"],
            lb=lb_q_eff,
            ub=ub_q_eff,
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
        )

        lb_d = np.clip(data["lb_down_occ"], 0.0, 100.0)
        ub_d = np.full_like(lb_d, 100.0)
        raw_dd = np.asarray(
            self.down_occ_model_.predict(data["X_dense"]), dtype=np.float64
        )
        adapter_d = fit_empirical_bayes_mechanism_adapter(
            mechanism="down_occ",
            delta_src=raw_dd,
            anchor=data["anchor_down_occ"],
            y_true=data["y_down_occ"],
            lb=lb_d,
            ub=ub_d,
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
        )
        self.adapters_ = {"q_eff": adapter_q, "down_occ": adapter_d}
        mech_dict = {k: v.to_dict() for k, v in self.adapters_.items()}
        return {"n_samples": int(data["n_rows"]), "mechanisms": mech_dict, **mech_dict}


class TargetOnlyLatentQueueEstimator(FactoredLatentQueueEstimator):
    """Matched factored estimator fit strictly on passive target logs (0 source rows)."""

    def adapt_few_shot(
        self,
        target_dataset: Mapping[str, Any],
        *,
        group_ids: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        if not self.is_fitted_:
            self.fit(target_dataset, sample_domains=None, random_state=42)
            return {
                "n_samples": int(np.asarray(target_dataset["X_halted"]).shape[0]),
                "mode": "target_only_direct_fit",
                "mechanisms": {
                    m: self.adapters_[m].to_dict() for m in MECHANISM_KEYS
                },
            }
        return super().adapt_few_shot(target_dataset, group_ids=group_ids)


class SourcePlaceboLatentQueueEstimator(FactoredLatentQueueEstimator):
    """Negative-transfer control permuting source residuals within each source domain."""

    def fit(
        self,
        dataset: Mapping[str, Any],
        *,
        sample_domains: Sequence[str] | None = None,
        random_state: int = 42,
    ) -> SourcePlaceboLatentQueueEstimator:
        data = _unpack_supervised_dataset(
            dataset, need_mechanisms=True, need_dense=False
        )
        n_rows = data["n_rows"]
        domains = sample_domains if sample_domains is not None else data["domains"]
        weights = compute_domain_balanced_weights(n_rows, domains)

        rng = np.random.default_rng(int(random_state))
        if domains is None:
            perm = rng.permutation(n_rows)
        else:
            dom_arr = np.asarray([str(d) for d in domains], dtype=object)
            perm = np.arange(n_rows, dtype=np.int64)
            for dom in sorted(set(dom_arr.tolist())):
                idx = np.flatnonzero(dom_arr == dom)
                perm[idx] = idx[rng.permutation(idx.size)]

        permuted_residuals = {
            m: (data[f"y_{m}"] - data[f"anchor_{m}"])[perm] for m in MECHANISM_KEYS
        }
        self._fit_from_unpacked(
            data,
            weights=weights,
            residuals=permuted_residuals,
            random_state=random_state,
        )
        return self


@dataclass(frozen=True)
class AnalyticalPressureConfig:
    """Universal analytical control law configuration (zero per-target-city tuning)."""

    law: str = "exact_gp"  # "exact_gp" | "spillback_gp" | "max_pressure"
    down_occ_weight: float = 0.02
    spillback_threshold: float = 40.0
    spillback_gamma: float = 0.80
    down_queue_weight: float = 0.0
    switch_hysteresis: float = 0.0
    use_maxred: bool = False


def compute_physics_baseline_estimates(
    bundle: LaneFeatureBundle,
    observer: Any,
) -> LaneStatePrediction:
    """Compute exact `Cons-GP` (`conservation_gp`) lane estimates for apples-to-apples pairing."""
    obs_map = observer.observations
    p_cv = max(float(observer.p_cv), 1e-6)
    in_to_out = getattr(observer, "in_to_out_lanes", {})

    n_lanes = len(bundle.lane_ids)
    n_halted = np.zeros(n_lanes, dtype=np.float64)
    n_moving = np.zeros(n_lanes, dtype=np.float64)
    down_occ = np.zeros(n_lanes, dtype=np.float64)
    q_eff = np.zeros(n_lanes, dtype=np.float64)

    for idx, lane in enumerate(bundle.lane_ids):
        obs = obs_map[lane]
        h_est = max(float(obs.shockwave_queue_est), float(obs.conservation_queue_est))
        m_est = max(
            0.0, float(obs.cv_veh_count) / p_cv - float(obs.cv_halted_count) / p_cv
        )
        occ_est = min(100.0, float(obs.cv_occ_pct) / p_cv)
        q_est = h_est + 0.35 * m_est + 0.025 * occ_est

        outs = [str(o) for o in in_to_out.get(lane, ()) if str(o) in obs_map]
        if outs:
            d_occ = float(
                np.mean([min(100.0, float(obs_map[o].cv_occ_pct) / p_cv) for o in outs])
            )
        else:
            d_occ = 0.0

        n_halted[idx] = h_est
        n_moving[idx] = m_est
        down_occ[idx] = d_occ
        q_eff[idx] = q_est

    return LaneStatePrediction(
        n_halted=n_halted,
        n_moving=n_moving,
        down_occ=down_occ,
        q_eff=q_eff,
        lane_ids=tuple(bundle.lane_ids),
    )


def _resolve_movement_downstream_value(
    in_lane: str,
    outs: Sequence[str],
    value_map: Mapping[str, float] | None,
    *,
    prefer_out_lanes: bool,
) -> float | None:
    """Resolve downstream metric from either incoming-lane-keyed or outgoing-lane-keyed dict."""
    if not outs or value_map is None:
        return None
    if prefer_out_lanes:
        out_vals = [float(value_map[o]) for o in outs if o in value_map]
        if out_vals:
            return float(np.mean(out_vals))
        if in_lane in value_map:
            return float(value_map[in_lane])
        return None
    if in_lane in value_map:
        return float(value_map[in_lane])
    out_vals = [float(value_map[o]) for o in outs if o in value_map]
    if out_vals:
        return float(np.mean(out_vals))
    return None


def select_phase_from_lane_estimates(
    *,
    info: Any,
    executor: Any,
    observer: Any,
    lane_q_eff: Mapping[str, float],
    lane_down_occ: Mapping[str, float],
    lane_down_q: Mapping[str, float] | None = None,
    config: AnalyticalPressureConfig = AnalyticalPressureConfig(),
) -> str:
    """Select feasible signal phase using universal analytical pressure law."""
    feasible = tuple(str(s) for s in executor.feasible_states_now())
    if len(feasible) == 1:
        return feasible[0]

    curr_green = getattr(
        executor, "current_green_state", getattr(executor, "current_state", None)
    )
    if config.use_maxred and observer is not None:
        from experiments.tsc_partial_cv_pilot_20261118.phase2_residual_model import (
            feasible_indices_under_max_red,
        )

        cand_indices = feasible_indices_under_max_red(
            info=info,
            feasible=feasible,
            observer=observer,
            current_green_state=curr_green,
        )
        candidates = tuple(feasible[i] for i in cand_indices)
    else:
        candidates = feasible

    if len(candidates) == 1:
        return candidates[0]

    incoming_set: set[str] = set()
    obs_incoming = getattr(observer, "incoming_lanes", None) if observer is not None else None
    if obs_incoming:
        incoming_set.update(str(l) for l in obs_incoming)
    else:
        for l in getattr(info, "incoming_lanes", ()):
            incoming_set.add(str(l))

    prefer_out_occ = bool(incoming_set) and any(
        str(k) not in incoming_set for k in lane_down_occ
    )
    prefer_out_q = (
        lane_down_q is not None
        and bool(incoming_set)
        and any(str(k) not in incoming_set for k in lane_down_q)
    )

    law = str(config.law)
    if law not in {"exact_gp", "spillback_gp", "max_pressure"}:
        raise ValueError(f"Unsupported analytical control law: {law!r}")

    best_state = candidates[0]
    best_score = -float("inf")

    theta = float(config.spillback_threshold)
    gamma = float(np.clip(config.spillback_gamma, 0.0, 1.0))
    w_occ = float(config.down_occ_weight)
    w_dq = (
        float(config.down_queue_weight)
        if law != "max_pressure" or config.down_queue_weight > 0.0
        else 1.0
    )

    for state in candidates:
        green_lanes: list[str] = []
        lane_outs: dict[str, list[str]] = {}
        for link_idx, char in enumerate(state):
            if char not in GREEN_CHARS or link_idx >= len(info.controlled_links):
                continue
            link_group = info.controlled_links[link_idx]
            if not link_group or not link_group[0]:
                continue
            in_lane = str(link_group[0][0])
            out_lane = (
                str(link_group[0][1])
                if len(link_group[0]) >= 2 and link_group[0][1]
                else ""
            )
            if in_lane not in green_lanes:
                green_lanes.append(in_lane)
            if out_lane:
                lane_outs.setdefault(in_lane, [])
                if out_lane not in lane_outs[in_lane]:
                    lane_outs[in_lane].append(out_lane)

        if not green_lanes:
            score = 0.0
        else:
            q_green = 0.0
            down_occ_vals: list[float] = []
            down_q_vals: list[float] = []

            for in_lane in green_lanes:
                q_up = float(lane_q_eff.get(in_lane, 0.0))
                outs = lane_outs.get(in_lane, [])
                if not outs and observer is not None:
                    outs = list(getattr(observer, "in_to_out_lanes", {}).get(in_lane, ()))

                d_occ = _resolve_movement_downstream_value(
                    in_lane, outs, lane_down_occ, prefer_out_lanes=prefer_out_occ
                )
                if d_occ is not None:
                    down_occ_vals.append(d_occ)

                if w_dq != 0.0:
                    d_q = _resolve_movement_downstream_value(
                        in_lane, outs, lane_down_q, prefer_out_lanes=prefer_out_q
                    )
                    if d_q is None and outs:
                        out_q_direct = [
                            float(lane_q_eff[o]) for o in outs if o in lane_q_eff
                        ]
                        if out_q_direct:
                            d_q = float(np.mean(out_q_direct))
                        elif d_occ is not None:
                            d_q = 0.25 * d_occ
                    if d_q is not None:
                        down_q_vals.append(d_q)

                if law == "spillback_gp" and d_occ is not None:
                    spill_ratio = float(
                        np.clip(
                            (d_occ - theta) / max(100.0 - theta, 1.0),
                            0.0,
                            1.0,
                        )
                    )
                    q_green += (1.0 - gamma * spill_ratio) * q_up
                else:
                    q_green += q_up

            o_down = float(np.mean(down_occ_vals)) if down_occ_vals else 0.0
            q_down = float(np.sum(down_q_vals)) if down_q_vals else 0.0
            score = q_green - w_occ * o_down - w_dq * q_down

        if (
            config.switch_hysteresis != 0.0
            and curr_green is not None
            and state == str(curr_green)
        ):
            score += float(config.switch_hysteresis)

        if score > best_score + 1e-12:
            best_score = score
            best_state = state

    return best_state

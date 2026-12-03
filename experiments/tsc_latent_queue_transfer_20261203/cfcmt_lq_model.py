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
    DENSE_DECONF_COL_INDICES,
    DENSE_DECONF_FEATURE_NAMES,
    DENSE_FEATURE_NAMES,
    HALTED_FEATURE_NAMES,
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
    """Ridge-shrunk affine residual adapter `delta_cal = a * delta_src + b` around `(1, 0)`.

    When `gate_positive_bias_to_active_red` is True (used for `halted` adaptation),
    any positive additive offset `b > 0` is applied strictly to red or CV-halted
    lanes (`active_red_mask`), preventing few-shot calibration from injecting a
    constant positive green-phase lock-in floor on drained green approaches.
    """

    mechanism: str
    a: float = 1.0
    b: float = 0.0
    shrinkage_lambda: float = 1e6
    oof_mse_before: float = 0.0
    oof_mse_after: float = 0.0
    oof_mse_best_candidate: float | None = None
    gate_positive_bias_to_active_red: bool = False

    def transform(
        self,
        delta_src: np.ndarray,
        *,
        active_red_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        d = np.asarray(delta_src, dtype=np.float64)
        if (
            self.gate_positive_bias_to_active_red
            and active_red_mask is not None
            and self.b > 0.0
        ):
            mask = np.asarray(active_red_mask, dtype=bool).ravel()
            b_eff = np.where(mask, float(self.b), 0.0)
            return self.a * d + b_eff
        return self.a * d + self.b

    def to_dict(self) -> dict[str, float | str | bool]:
        best_cand = (
            float(self.oof_mse_best_candidate)
            if self.oof_mse_best_candidate is not None
            else float(self.oof_mse_after)
        )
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
            "oof_mse_best_candidate": best_cand,
            "gate_positive_bias_to_active_red": bool(
                self.gate_positive_bias_to_active_red
            ),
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
    """Construct deterministic seed folds, or use row folds for ungrouped data."""
    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        if g_arr.shape != (n_samples,):
            raise ValueError(
                f"group_ids must contain one seed per row (expected {n_samples}, got shape {g_arr.shape})."
            )
        uniq = sorted({g.item() if hasattr(g, "item") else g for g in g_arr}, key=str)
        if len(uniq) < 2:
            raise ValueError("Seed OOF CV requires at least two unique group_ids (seeds).")
        val0 = np.isin(g_arr, np.asarray(uniq[0::2], dtype=g_arr.dtype))
        return [(~val0, val0), (val0, ~val0)]

    if n_samples < 2:
        return []
    mid = n_samples // 2
    val0 = np.zeros(n_samples, dtype=bool)
    val0[:mid] = True
    val1 = ~val0
    return [(~val0, val0), (~val1, val1)]


DEFAULT_MIN_REL_OOF_IMPROVEMENT: float = 0.05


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
    refit_upper_bound: np.ndarray | None = None,
    gate_positive_bias_to_active_red: bool = False,
    min_rel_oof_improvement: float = DEFAULT_MIN_REL_OOF_IMPROVEMENT,
) -> EmpiricalBayesMechanismAdapter:
    """Select shrinkage `lambda` via 2-fold OOF sandwiched MSE and refit on full target sample."""
    d = np.asarray(delta_src, dtype=np.float64).ravel()
    anc = np.asarray(anchor, dtype=np.float64).ravel()
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lb, dtype=np.float64).ravel()
    hi = np.maximum(np.asarray(ub, dtype=np.float64).ravel(), lo)

    n = d.size
    if n == 0:
        return EmpiricalBayesMechanismAdapter(
            mechanism=mechanism,
            gate_positive_bias_to_active_red=gate_positive_bias_to_active_red,
        )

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
            gate_positive_bias_to_active_red=gate_positive_bias_to_active_red,
        )

    r_target = y - anc
    best_lam = float(shrinkage_grid[0])
    best_fitted_oof_mse = float("inf")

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
        if oof_mse < best_fitted_oof_mse:
            best_fitted_oof_mse = oof_mse
            best_lam = float(lam)

    rel_req = max(float(min_rel_oof_improvement), 0.0)
    required_oof_mse = mse_before * (1.0 - rel_req)
    # Require strict positive baseline MSE and genuine relative improvement
    # (relative float tolerance only; never admit zero-gain adapters).
    admitted = (
        mse_before > 0.0
        and best_fitted_oof_mse < mse_before
        and best_fitted_oof_mse <= required_oof_mse * (1.0 + 1e-12)
    )
    if not admitted:
        return EmpiricalBayesMechanismAdapter(
            mechanism=mechanism,
            a=1.0,
            b=0.0,
            shrinkage_lambda=float(shrinkage_grid[0]),
            oof_mse_before=mse_before,
            oof_mse_after=mse_before,
            oof_mse_best_candidate=best_fitted_oof_mse,
            gate_positive_bias_to_active_red=gate_positive_bias_to_active_red,
        )

    if refit_upper_bound is not None:
        # The deployment bound comes from the full halted fit after OOF selection.
        r_target = np.clip(y, lo, np.maximum(lo, refit_upper_bound)) - anc
    a_full, b_full = _solve_ridge_affine_around_identity(d, r_target, best_lam)
    return EmpiricalBayesMechanismAdapter(
        mechanism=mechanism,
        a=a_full,
        b=b_full,
        shrinkage_lambda=best_lam,
        oof_mse_before=mse_before,
        oof_mse_after=best_fitted_oof_mse,
        oof_mse_best_candidate=best_fitted_oof_mse,
        gate_positive_bias_to_active_red=gate_positive_bias_to_active_red,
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
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Normalize flat `.npz` or nested dict datasets into a canonical dictionary."""
    out: dict[str, Any] = {
        name: np.asarray(dataset[name], dtype=np.float64)
        for name in dict.fromkeys(feature_names)
    }
    n_rows = int(out[feature_names[0]].shape[0])

    for m in MECHANISM_KEYS:
        out[f"anchor_{m}"] = _extract_array_field(
            dataset, (f"anchor_{m}",), ("anchors",), m, required=True
        ).ravel()
        out[f"y_{m}"] = _extract_array_field(
            dataset, (f"y_{m}",), ("targets", "y"), m, required=True
        ).ravel()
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

    if "lane_lengths" in dataset and dataset["lane_lengths"] is not None:
        out["lane_lengths"] = np.asarray(
            dataset["lane_lengths"], dtype=np.float64
        ).ravel()
    else:
        out["lane_lengths"] = np.maximum(out["ub_halted"] * JAM_SPACING_M, 5.0)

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

    _feature_names = ("X_halted", "X_moving", "X_down_occ")
    _halted_feature_schema: tuple[str, ...] = HALTED_FEATURE_NAMES
    _column_slices: tuple[tuple[int, ...] | None, ...] = (None, None, None)

    def _slice_mechanism_matrices(
        self,
        X_halted: np.ndarray,
        X_moving: np.ndarray,
        X_down_occ: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mats = (X_halted, X_moving, X_down_occ)
        out: list[np.ndarray] = []
        for mat, cols in zip(mats, self._column_slices):
            arr = np.asarray(mat, dtype=np.float64)
            out.append(arr[:, cols] if cols is not None else arr)
        return out[0], out[1], out[2]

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

    def _active_red_mask_from_halted_matrix(self, X_halted_mat: np.ndarray) -> np.ndarray:
        """Identify red or CV-halted rows (`is_green_now < 0.5` or `cv_halted_count > 0`)."""
        n_rows = int(X_halted_mat.shape[0])
        if n_rows == 0:
            return np.zeros(0, dtype=bool)
        schema = self._halted_feature_schema
        idx_green = schema.index("is_green_now")
        idx_cv_h = schema.index("cv_halted_count")
        return (X_halted_mat[:, idx_green] < 0.5) | (X_halted_mat[:, idx_cv_h] > 0.0)

    def _fit_from_unpacked(
        self,
        data: Mapping[str, Any],
        *,
        weights: np.ndarray,
        residuals: Mapping[str, np.ndarray],
        random_state: int,
    ) -> FactoredLatentQueueEstimator:
        seed_offsets = {"halted": 0, "moving": 101, "down_occ": 202}
        sliced = self._slice_mechanism_matrices(
            *(data[name] for name in self._feature_names)
        )
        self.models_ = {}
        for m, X_mat in zip(MECHANISM_KEYS, sliced):
            reg = _make_hgb_regressor(
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                random_state=int(random_state) + seed_offsets[m],
            )
            reg.fit(X_mat, residuals[m], sample_weight=weights)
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
        data = _unpack_supervised_dataset(dataset, feature_names=self._feature_names)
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
        if not getattr(self, "models_", None):
            raise RuntimeError(
                f"{type(self).__name__} checkpoint has no fitted mechanism heads. Refit the estimator."
            )
        n_rows = int(X_halted.shape[0])
        if n_rows == 0:
            return {m: np.zeros(0, dtype=np.float64) for m in MECHANISM_KEYS}
        Xh_s, Xm_s, Xd_s = self._slice_mechanism_matrices(X_halted, X_moving, X_down_occ)
        return {
            "halted": np.asarray(
                self.models_["halted"].predict(Xh_s), dtype=np.float64
            ),
            "moving": np.asarray(
                self.models_["moving"].predict(Xm_s), dtype=np.float64
            ),
            "down_occ": np.asarray(
                self.models_["down_occ"].predict(Xd_s), dtype=np.float64
            ),
        }

    def predict(self, bundle: LaneFeatureBundle) -> LaneStatePrediction:
        raw_mats = tuple(getattr(bundle, name) for name in self._feature_names)
        Xh_s, _, _ = self._slice_mechanism_matrices(*raw_mats)
        raw_res = self._predict_raw_source_residuals(*raw_mats)
        active_red = self._active_red_mask_from_halted_matrix(Xh_s)
        cal_res = {
            m: (
                self.adapters_[m].transform(
                    raw_res[m],
                    active_red_mask=active_red if m == "halted" else None,
                )
                if m in self.adapters_
                else raw_res[m]
            )
            for m in MECHANISM_KEYS
        }

        lane_lengths = np.maximum(
            np.asarray(bundle.lane_lengths, dtype=np.float64), 5.0
        )
        lb_halted = np.asarray(bundle.lower_bounds["halted"], dtype=np.float64)
        lb_moving = np.asarray(bundle.lower_bounds["moving"], dtype=np.float64)
        ub_halted = np.minimum(bundle.upper_bounds["halted"], lane_lengths / JAM_SPACING_M)
        ub_halted_eff = np.maximum(lb_halted, ub_halted - lb_moving)
        n_halted = np.clip(
            bundle.anchors["halted"] + cal_res["halted"], lb_halted, ub_halted_eff
        )
        n_moving = np.clip(
            bundle.anchors["moving"] + cal_res["moving"],
            lb_moving,
            np.maximum(lb_moving, ub_halted - n_halted),
        )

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
        """Fit Empirical-Bayes affine adapters per mechanism via 2-fold OOF."""
        if not self.is_fitted_:
            raise RuntimeError(
                f"{type(self).__name__} must be fit() on source data before adapt_few_shot()."
            )
        data = _unpack_supervised_dataset(target_dataset, feature_names=self._feature_names)
        groups = group_ids if group_ids is not None else data["groups"]
        groups = np.asarray(groups) if groups is not None else None
        folds = _build_two_fold_masks(data["n_rows"], groups)
        raw_res = self._predict_raw_source_residuals(
            *(data[name] for name in self._feature_names)
        )

        lb_halted = data["lb_halted"]
        lb_moving = data["lb_moving"]
        lane_cap = np.maximum(data["lane_lengths"], 5.0) / JAM_SPACING_M
        ub_halted = np.minimum(data["ub_halted"], lane_cap)
        ub_halted_eff = np.maximum(lb_halted, ub_halted - lb_moving)
        anchor_halted = data["anchor_halted"]
        y_halted = data["y_halted"]
        delta_halted = raw_res["halted"]
        Xh_s, _, _ = self._slice_mechanism_matrices(
            *(data[name] for name in self._feature_names)
        )
        active_red = self._active_red_mask_from_halted_matrix(Xh_s)

        # Strict fold-local Red-Gated halted adaptation:
        # 1. Fold eligibility depends ONLY on that fold's training split (zero held-out
        #    feature leakage).
        # 2. Positive additive bias `b > 0` is ALWAYS gated off drained green lanes; under
        #    sparse active-red support we retain the zero-shot identity prior `(1, 0)`
        #    rather than ever falling back to ungated green-floor fitting.
        oof_halted_pred = np.clip(anchor_halted + delta_halted, lb_halted, ub_halted_eff)
        for train, val in folds:
            train_h = train & active_red
            if int(np.sum(train_h)) < 2:
                fold_adapter = EmpiricalBayesMechanismAdapter(
                    mechanism="halted",
                    a=1.0,
                    b=0.0,
                    shrinkage_lambda=float(self.shrinkage_grid[0]),
                    gate_positive_bias_to_active_red=True,
                )
            else:
                train_groups = groups[train_h] if groups is not None else None
                if train_groups is not None and len(set(train_groups.tolist())) == 1:
                    # A single training seed cannot support inner seed CV.
                    a, b = _solve_ridge_affine_around_identity(
                        delta_halted[train_h],
                        y_halted[train_h] - anchor_halted[train_h],
                        self.shrinkage_grid[0],
                    )
                    fold_adapter = EmpiricalBayesMechanismAdapter(
                        mechanism="halted",
                        a=a,
                        b=b,
                        shrinkage_lambda=float(self.shrinkage_grid[0]),
                        gate_positive_bias_to_active_red=True,
                    )
                else:
                    fold_adapter = fit_empirical_bayes_mechanism_adapter(
                        mechanism="halted",
                        delta_src=delta_halted[train_h],
                        anchor=anchor_halted[train_h],
                        y_true=y_halted[train_h],
                        lb=lb_halted[train_h],
                        ub=ub_halted_eff[train_h],
                        group_ids=train_groups,
                        shrinkage_grid=self.shrinkage_grid,
                        gate_positive_bias_to_active_red=True,
                    )
            delta_val = fold_adapter.transform(
                delta_halted[val], active_red_mask=active_red[val]
            )
            oof_halted_pred[val] = np.clip(
                anchor_halted[val] + delta_val, lb_halted[val], ub_halted_eff[val]
            )

        has_full_active_support = bool(
            int(np.sum(active_red)) >= 2
            and (groups is None or len(set(groups[active_red].tolist())) >= 2)
        )
        if has_full_active_support:
            adapter_h = fit_empirical_bayes_mechanism_adapter(
                mechanism="halted",
                delta_src=delta_halted[active_red],
                anchor=anchor_halted[active_red],
                y_true=y_halted[active_red],
                lb=lb_halted[active_red],
                ub=ub_halted_eff[active_red],
                group_ids=groups[active_red] if groups is not None else None,
                shrinkage_grid=self.shrinkage_grid,
                gate_positive_bias_to_active_red=True,
            )
        else:
            pred_zero_h = np.clip(anchor_halted + delta_halted, lb_halted, ub_halted_eff)
            mse_zero_h = float(np.mean((pred_zero_h - y_halted) ** 2)) if data["n_rows"] else 0.0
            adapter_h = EmpiricalBayesMechanismAdapter(
                mechanism="halted",
                a=1.0,
                b=0.0,
                shrinkage_lambda=float(self.shrinkage_grid[0]),
                oof_mse_before=mse_zero_h,
                oof_mse_after=mse_zero_h,
                oof_mse_best_candidate=mse_zero_h,
                gate_positive_bias_to_active_red=True,
            )
        n_halted_cal = np.clip(
            anchor_halted
            + adapter_h.transform(delta_halted, active_red_mask=active_red),
            lb_halted,
            ub_halted_eff,
        )

        adapter_m = fit_empirical_bayes_mechanism_adapter(
            mechanism="moving",
            delta_src=raw_res["moving"],
            anchor=data["anchor_moving"],
            y_true=data["y_moving"],
            lb=lb_moving,
            ub=np.maximum(lb_moving, ub_halted - oof_halted_pred),
            group_ids=groups,
            shrinkage_grid=self.shrinkage_grid,
            refit_upper_bound=np.maximum(lb_moving, ub_halted - n_halted_cal),
        )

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


class DenseH2OLatentQueueEstimator(FactoredLatentQueueEstimator):
    """Capacity-matched Dense-H2O-LQ with the full feature matrix at each head."""

    _feature_names = ("X_dense",) * len(MECHANISM_KEYS)
    _halted_feature_schema: tuple[str, ...] = DENSE_FEATURE_NAMES


class DeconfoundedDenseH2OLatentQueueEstimator(FactoredLatentQueueEstimator):
    """Capacity-matched unfactored Dense-H2O-LQ excluding static road geometry.

    Isolates static-geometry deconfounding (`Dense-H2O-LQ` vs `Deconfounded-Dense-H2O-LQ`)
    from 3-mechanism causal parent factoring (`Deconfounded-Dense-H2O-LQ` vs `CFCMT-LQ`).
    """

    _feature_names = ("X_dense",) * len(MECHANISM_KEYS)
    _halted_feature_schema: tuple[str, ...] = DENSE_DECONF_FEATURE_NAMES
    _column_slices: tuple[tuple[int, ...] | None, ...] = (
        DENSE_DECONF_COL_INDICES,
        DENSE_DECONF_COL_INDICES,
        DENSE_DECONF_COL_INDICES,
    )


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
        data = _unpack_supervised_dataset(dataset, feature_names=self._feature_names)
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
    if not prefer_out_lanes and in_lane in value_map:
        return float(value_map[in_lane])
    out_vals = [float(value_map[o]) for o in outs if o in value_map]
    return float(np.mean(out_vals)) if out_vals else None


def _green_lane_exits(info: Any, state: str) -> dict[str, list[str]]:
    """Return the unique exits for each green inlet, in controlled-link order."""
    lane_outs: dict[str, list[str]] = {}
    for link_idx, char in enumerate(state):
        if char not in GREEN_CHARS or link_idx >= len(info.controlled_links):
            continue
        link_group = info.controlled_links[link_idx]
        if not link_group or not link_group[0]:
            continue
        link = link_group[0]
        exits = lane_outs.setdefault(str(link[0]), [])
        out_lane = str(link[1]) if len(link) >= 2 and link[1] else ""
        if out_lane and out_lane not in exits:
            exits.append(out_lane)
    return lane_outs


def select_phase_from_lane_estimates(
    *,
    info: Any,
    executor: Any,
    observer: Any,
    lane_q_eff: Mapping[str, float],
    lane_down_occ: Mapping[str, float],
    lane_down_q: Mapping[str, float] | None = None,
    config: AnalyticalPressureConfig = AnalyticalPressureConfig(),
    downstream_by_out_lane: bool | None = None,
) -> str:
    """Select a feasible phase, with explicit downstream keying for overlapping lane IDs."""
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

    candidate_movements = [(state, _green_lane_exits(info, state)) for state in candidates]
    if downstream_by_out_lane is None:
        green_inlets = {lane for _, movements in candidate_movements for lane in movements}
        green_exits = {
            lane for _, movements in candidate_movements for exits in movements.values()
            for lane in exits
        }
        incoming = getattr(observer, "incoming_lanes", None) or getattr(info, "incoming_lanes", ())
        incoming_set = set(map(str, incoming)) | green_inlets

        def uses_outgoing_keys(values: Mapping[str, float] | None) -> bool:
            if values is None:
                return False
            matched_exits = green_exits.intersection(values)
            return bool(matched_exits) and (
                bool(matched_exits - incoming_set) or green_inlets.isdisjoint(values)
            )

        prefer_out_occ = uses_outgoing_keys(lane_down_occ)
        prefer_out_q = uses_outgoing_keys(lane_down_q)
    else:
        prefer_out_occ = prefer_out_q = downstream_by_out_lane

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

    for state, lane_outs in candidate_movements:
        if not lane_outs:
            score = 0.0
        else:
            q_green = 0.0
            down_occ_vals: list[float] = []
            down_q_vals: list[float] = []

            for in_lane, active_outs in lane_outs.items():
                q_up = float(lane_q_eff.get(in_lane, 0.0))
                obs_outs = active_outs or getattr(observer, "in_to_out_lanes", {}).get(in_lane, ())

                d_occ = _resolve_movement_downstream_value(
                    in_lane, active_outs if prefer_out_occ else obs_outs,
                    lane_down_occ, prefer_out_lanes=prefer_out_occ,
                )
                if d_occ is not None:
                    down_occ_vals.append(d_occ)

                if w_dq != 0.0:
                    queue_outs = active_outs if prefer_out_q else obs_outs
                    d_q = _resolve_movement_downstream_value(
                        in_lane, queue_outs, lane_down_q, prefer_out_lanes=prefer_out_q
                    )
                    if d_q is None and queue_outs:
                        out_q_direct = [
                            float(lane_q_eff[o]) for o in queue_outs if o in lane_q_eff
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
            score = q_green - w_occ * o_down
            if down_q_vals:
                score -= w_dq * float(np.sum(down_q_vals))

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

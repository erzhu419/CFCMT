"""Pure-Python unit & synthetic integration tests for Route-A CFCMT-LQ pipeline.

Runs cleanly in local WSL with zero `libsumo` dependency.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from experiments.tsc_latent_queue_transfer_20261203 import route_a_pipeline
from experiments.tsc_latent_queue_transfer_20261203.lane_features import (
    DENSE_FEATURE_NAMES,
    DOWN_OCC_FEATURE_NAMES,
    HALTED_FEATURE_NAMES,
    JAM_SPACING_M,
    MOVING_FEATURE_NAMES,
    reconstruct_effective_lane_demand,
)
from experiments.tsc_latent_queue_transfer_20261203.route_a_pipeline import (
    CLOSED_LOOP_POLICIES,
    load_control_law_config,
    run_eval_closed_loop,
    run_fit_models,
    slice_dataset_by_budget_minutes,
)
from experiments.tsc_latent_queue_transfer_20261203.scenario_registry import (
    ADAPT_SEEDS,
    DEV_SEEDS,
    TARGET_FAMILIES,
    audit_result_dir_hygiene,
    validate_data_and_result_dirs,
)
from experiments.tsc_latent_queue_transfer_20261203.stage0_dev_diagnostic import (
    run_stage0_dev_diagnostic,
    validate_stage0_seeds,
)
from experiments.tsc_latent_queue_transfer_20261203.stats_audit import (
    build_city_summary_tables,
    holm_bonferroni,
    paired_block_sign_flip_and_bootstrap,
    paired_three_city_audit,
    render_version_report_md,
)


def _mock_eval_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Deterministic pure-Python mock worker for closed-loop evaluation smoke test."""
    pol = str(task["policy"])
    seed = int(task["seed"])
    fam = str(task["family"])
    fam_base = {"la": 42.0, "jinan": 58.0, "saltlake": 75.0}[fam]
    pol_offset = {
        "oracle_gp": -14.0,
        "oracle_mp": -15.0,
        "oracle_sagp": -16.0,
        "cons_gp": 8.0,
        "maxred_cons_gp": 6.5,
        "cons_mp": 6.0,
        "cons_sagp": 5.5,
        "cfcmt_lq_b0_gp": 1.0,
        "cfcmt_lq_b0_mp": -1.0,
        "cfcmt_lq_b0_sagp": -2.0,
        "cfcmt_lq_fs30m_gp": -0.5,
        "cfcmt_lq_fs30m_mp": -3.0,
        "cfcmt_lq_fs30m_sagp": -4.0,
        "cfcmt_lq_fs60m_mp": -3.5,
        "cfcmt_lq_fs60m_sagp": -4.5,
        "dense_h2o_lq_b0_mp": 2.0,
        "dense_h2o_lq_b0_sagp": 2.5,
        "deconf_dense_h2o_lq_b0_mp": 0.8,
        "deconf_dense_h2o_lq_b0_sagp": 1.1,
        "target_only_lq_fs30m_mp": 3.5,
        "target_only_lq_fs30m_sagp": 4.0,
        "source_placebo_lq_b0_mp": 8.5,
        "source_placebo_lq_b0_sagp": 9.0,
    }[pol]
    jitter = float((seed % 17) * 0.25)
    scenario_offset = 50.0 if task["scenario"] == "jinan_3x4_real_2000" else 0.0
    wait = fam_base + pol_offset + jitter + scenario_offset
    return {
        "family": fam,
        "scenario": str(task["scenario"]),
        "seed": seed,
        "policy": pol,
        "mean_waiting_sec": round(wait, 4),
        "system_vehicle_hours": round(wait * 1.8, 4),
        "completion_ratio": 0.96,
        "switch_count": 48,
        "spillback_occ40_frac": 0.04,
        "collision_incidents": 0,
        "starting_teleports": 0,
    }


def _make_synthetic_dataset(
    *,
    n_rows: int,
    domains: tuple[str, ...],
    seeds: tuple[int, ...],
    rng_seed: int,
    bias_shift: float = 0.0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    X_h = rng.normal(size=(n_rows, len(HALTED_FEATURE_NAMES))).astype(np.float32)
    X_m = rng.normal(size=(n_rows, len(MOVING_FEATURE_NAMES))).astype(np.float32)
    X_d = rng.normal(size=(n_rows, len(DOWN_OCC_FEATURE_NAMES))).astype(np.float32)
    X_dense = rng.normal(size=(n_rows, len(DENSE_FEATURE_NAMES))).astype(np.float32)

    lengths = rng.uniform(120.0, 260.0, size=n_rows).astype(np.float32)
    cap = lengths / JAM_SPACING_M
    lb_h = rng.uniform(0.0, 2.0, size=n_rows).astype(np.float32)
    ub_h = np.maximum(cap, lb_h + 1.0).astype(np.float32)
    anc_h = np.clip(lb_h + rng.uniform(1.0, 6.0, size=n_rows), lb_h, ub_h).astype(np.float32)

    lb_m = rng.uniform(0.0, 1.5, size=n_rows).astype(np.float32)
    ub_m = np.maximum(cap, lb_m + 1.0).astype(np.float32)
    anc_m = np.clip(lb_m + rng.uniform(0.5, 4.0, size=n_rows), lb_m, ub_m).astype(np.float32)

    lb_d = rng.uniform(0.0, 5.0, size=n_rows).astype(np.float32)
    ub_d = np.full(n_rows, 100.0, dtype=np.float32)
    anc_d = np.clip(lb_d + rng.uniform(5.0, 35.0, size=n_rows), lb_d, ub_d).astype(np.float32)

    y_h = np.clip(anc_h + 1.2 * X_h[:, 0] + bias_shift + rng.normal(0, 0.3, n_rows), lb_h, ub_h).astype(np.float32)
    y_m = np.clip(anc_m + 0.8 * X_m[:, 0] + 0.5 * bias_shift + rng.normal(0, 0.25, n_rows), lb_m, np.maximum(lb_m, cap - y_h)).astype(np.float32)
    y_d = np.clip(anc_d + 4.0 * X_d[:, 0] + 2.0 * bias_shift + rng.normal(0, 1.0, n_rows), lb_d, ub_d).astype(np.float32)
    y_q = reconstruct_effective_lane_demand(y_h, y_m, lengths).astype(np.float32)

    seed_ids = np.array([seeds[i % len(seeds)] for i in range(n_rows)], dtype=np.int32)
    epochs = np.linspace(60.0, 3590.0, n_rows, dtype=np.float32)
    dom_ids = np.array([domains[i % len(domains)] for i in range(n_rows)])
    scen_ids = np.array([f"scen_{d}" for d in dom_ids])

    return {
        "X_halted": X_h, "X_moving": X_m, "X_down_occ": X_d, "X_dense": X_dense,
        "anchor_halted": anc_h, "anchor_moving": anc_m, "anchor_down_occ": anc_d,
        "lb_halted": lb_h, "lb_moving": lb_m, "lb_down_occ": lb_d,
        "ub_halted": ub_h, "ub_moving": ub_m, "ub_down_occ": ub_d,
        "lane_lengths": lengths, "y_halted": y_h, "y_moving": y_m, "y_q_eff": y_q, "y_down_occ": y_d,
        "epoch_sec": epochs, "seed_ids": seed_ids, "scenario_ids": scen_ids, "domain_ids": dom_ids,
    }


def test_data_vs_result_dir_separation_and_hygiene(tmp_path: Path) -> None:
    d_dir = tmp_path / "data"
    r_dir = tmp_path / "results"
    assert validate_data_and_result_dirs(d_dir, r_dir) == (d_dir.resolve(), r_dir.resolve())

    with pytest.raises(ValueError, match="separate"):
        validate_data_and_result_dirs(r_dir, r_dir)
    with pytest.raises(ValueError, match="nested"):
        validate_data_and_result_dirs(r_dir / "nested_data", r_dir)
    with pytest.raises(ValueError, match="nested"):
        validate_data_and_result_dirs(d_dir, d_dir / "nested_results")

    (r_dir / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
    assert audit_result_dir_hygiene(r_dir)["file_count"] == 1

    bad_npz = r_dir / "leaked.npz"
    bad_npz.write_bytes(b"NPZ")
    with pytest.raises(RuntimeError, match="SERVER-DATA-ONLY VIOLATION"):
        audit_result_dir_hygiene(r_dir)
    bad_npz.unlink()

    bad_pkl = r_dir / "leaked.pkl"
    bad_pkl.write_bytes(b"PKL")
    with pytest.raises(RuntimeError, match="SERVER-DATA-ONLY VIOLATION"):
        audit_result_dir_hygiene(r_dir)
    bad_pkl.unlink()


def test_stage0_virgin_seed_leak_guard(tmp_path: Path) -> None:
    assert validate_stage0_seeds(DEV_SEEDS) == DEV_SEEDS
    for bad in ([920101], [930101], [7077, 920101], [5057]):
        with pytest.raises(ValueError):
            validate_stage0_seeds(bad)

    with pytest.raises(ValueError, match="VIRGIN-SEED LEAK"):
        run_stage0_dev_diagnostic(
            data_dir=tmp_path / "data",
            result_dir=tmp_path / "results",
            seeds=(920101, 920102),
        )


def test_stats_audit_exact_sign_flip_holm_and_bootstrap() -> None:
    adj = holm_bonferroni([0.04, 0.01, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.06, 0.03, 0.06, 0.02], atol=1e-12)

    # 2 independent panels (n1=4, n2=3 -> 2^7 = 128 exact flips).
    # All entries strictly negative -> only all-(+1) and all-(-1) achieve max |sum|: p = 2/128.
    b1 = np.array([[-2.0, -4.0], [-3.0, -5.0], [-1.5, -3.5], [-2.5, -4.5]])
    b2 = np.array([[-1.0, -2.0], [-2.0, -3.0], [-1.5, -2.5]])
    means, ci, raw_p = paired_block_sign_flip_and_bootstrap([b1, b2], n_bootstrap=10_000, rng_seed=20261119)
    np.testing.assert_allclose(means, b1.mean(axis=0) + b2.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(raw_p, [2.0 / 128.0, 2.0 / 128.0], atol=1e-12)
    assert np.all(ci[:, 0] <= means) and np.all(means <= ci[:, 1])

    # Determinism check
    _, ci2, _ = paired_block_sign_flip_and_bootstrap([b1, b2], n_bootstrap=10_000, rng_seed=20261119)
    np.testing.assert_allclose(ci, ci2, atol=1e-12)

    _, _, near_tie_p = paired_block_sign_flip_and_bootstrap([np.array([[1.0], [4e-9]])], n_bootstrap=8)
    np.testing.assert_array_equal(near_tie_p, [1.0])
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            paired_block_sign_flip_and_bootstrap([np.array([[bad]])], n_bootstrap=8)

    # Full 3-city paired audit + report rendering
    rows = []
    for fam, seeds in (("la", (920101, 920102, 920103)), ("jinan", (920101, 920102, 920103)), ("saltlake", (930101, 930102, 930103))):
        for s in seeds:
            rows.append({"family": fam, "scenario": f"{fam}_s", "seed": s, "policy": "cand", "mean_waiting_sec": 30.0 + (s % 5), "system_vehicle_hours": 60.0 + (s % 5), "completion_ratio": 0.98})
            rows.append({"family": fam, "scenario": f"{fam}_s", "seed": s, "policy": "base_a", "mean_waiting_sec": 40.0 + (s % 5), "system_vehicle_hours": 75.0 + (s % 5), "completion_ratio": 0.95})
            rows.append({"family": fam, "scenario": f"{fam}_s", "seed": s, "policy": "base_b", "mean_waiting_sec": 35.0 + (s % 5), "system_vehicle_hours": 68.0 + (s % 5), "completion_ratio": 0.96})

    tables = build_city_summary_tables(rows)
    audit = paired_three_city_audit(rows, candidate_policy="cand", comparator_policies=("base_a", "base_b"))
    assert audit["comparisons"]["base_a"]["mean_waiting_sec"]["mean_diff"] == pytest.approx(-10.0)
    assert audit["comparisons"]["base_a"]["mean_waiting_sec"]["raw_p"] == pytest.approx(2.0 / 64.0)
    assert audit["comparisons"]["base_a"]["mean_waiting_sec"]["holm_p"] >= audit["comparisons"]["base_a"]["mean_waiting_sec"]["raw_p"]
    md = render_version_report_md(title="Test Report", metadata={"split": "unit"}, city_tables=tables, paired_audits={"cand": audit})
    assert "## 3-City Equal-Weight Closed-Loop Summary" in md and "`base_a`" in md


def test_few_shot_budget_uses_observed_scenario_seed_pairs() -> None:
    dataset = {
        "scenario_ids": np.array(["a", "a", "b", "b", "a", "a"]),
        "seed_ids": np.array([1, 2, 1, 1, 1, 2]),
        "epoch_sec": np.array([60.0, 359.0, 359.0, 360.0, 360.0, 361.0]),
    }
    assert slice_dataset_by_budget_minutes(dataset, 15)["epoch_sec"].tolist() == [60.0, 359.0, 359.0]
    late = {k: v[3:] for k, v in dataset.items()}
    with pytest.raises(ValueError, match="No passive rows"):
        slice_dataset_by_budget_minutes(late, 15)


def test_synthetic_fit_adapt_and_mock_eval_end_to_end(tmp_path: Path) -> None:
    d_dir = tmp_path / "server_data"
    r_dir = tmp_path / "compact_results"
    ds_dir = d_dir / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)

    src_ds = _make_synthetic_dataset(n_rows=360, domains=("hangzhou", "cologne", "atlanta"), seeds=(2027, 3037), rng_seed=11)
    np.savez_compressed(ds_dir / "source_passive_p10.npz", **src_ds)
    for idx, fam in enumerate(TARGET_FAMILIES):
        t_ds = _make_synthetic_dataset(n_rows=240, domains=(fam,), seeds=ADAPT_SEEDS, rng_seed=101 + idx, bias_shift=0.8)
        offset = np.where(t_ds["epoch_sec"] >= 1860.0, 1.25, 50.0)
        t_ds["cons_gp_estimates"] = np.column_stack([
            t_ds[f"y_{key}"] + offset for key in ("halted", "moving", "q_eff", "down_occ")
        ])
        np.savez_compressed(ds_dir / f"target_adapt_{fam}_p10_d-1.npz", **t_ds)
        assert slice_dataset_by_budget_minutes(t_ds, 15)["y_halted"].shape[0] < slice_dataset_by_budget_minutes(t_ds, 60)["y_halted"].shape[0]

    fit_summary = run_fit_models(data_dir=d_dir, result_dir=r_dir, p_cv=0.10, adapt_draw_index=-1)
    assert set(fit_summary["by_family"]) == set(TARGET_FAMILIES)
    for audit in fit_summary["by_family"].values():
        assert audit["physics_anchor"] != audit["cons_gp_estimator"]
        assert set(audit["cons_gp_estimator"].values()) == {1.25}
    m_dir = d_dir / "models" / "p10_d-1"
    for expected in ("cfcmt_lq_b0.pkl", "dense_h2o_lq_b0.pkl", "deconf_dense_h2o_lq_b0.pkl", "source_placebo_lq_b0.pkl", "cfcmt_lq_fs15m_la.pkl", "cfcmt_lq_fs30m_la.pkl", "cfcmt_lq_fs60m_la.pkl", "target_only_lq_fs30m_la.pkl"):
        assert (m_dir / expected).is_file()

    # Create dummy target .sumocfg paths matching scenario_registry
    staged = tmp_path / "staged"
    ext = tmp_path / "ext"
    for scen in ("la_1x4", "jinan_3x4_real", "jinan_3x4_real_2000", "jinan_3x4_real_2500"):
        p = staged / scen / f"{scen}.sumocfg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("<configuration/>\n", encoding="utf-8")
    for scen in ("saltlake_400s_peak", "saltlake_state_peak"):
        p = ext / scen / f"{scen}.sumocfg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("<configuration/>\n", encoding="utf-8")

    law_json = tmp_path / "stage0_law.json"
    law_json.write_text(json.dumps({"recommended_universal_sagp_config": {"law": "spillback_gp", "spillback_threshold": 40.0, "spillback_gamma": 0.60}}), encoding="utf-8")
    assert load_control_law_config(law_json).spillback_gamma == pytest.approx(0.60)

    eval_summary = run_eval_closed_loop(
        data_dir=d_dir, result_dir=r_dir, staged_scenarios_dir=staged, ext_targets_dir=ext,
        eval_split="dev", p_cv=0.10, workers=1, control_law_json=law_json, enable_resume=True,
        worker_fn=_mock_eval_worker,
    )
    assert set(eval_summary["city_tables"]["equal_weight_3city"]) == set(CLOSED_LOOP_POLICIES)
    assert "cfcmt_lq_fs30m_sagp" in eval_summary["paired_audits"]
    assert (r_dir / "offline_model_audit.json").is_file()
    assert (r_dir / "closed_loop_summary.json").is_file()
    assert (r_dir / "version_report.md").is_file()

    hygiene = audit_result_dir_hygiene(r_dir)
    assert hygiene["total_bytes"] < 500 * 1024
    assert all(not f.endswith((".npz", ".pkl")) for f in hygiene["files"])


def test_eval_resume_fingerprints_and_validates_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    model_path = data_dir / "models/p10_d-1/cfcmt_lq_b0.pkl"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"first model")
    monkeypatch.setattr(route_a_pipeline, "resolve_target_scenarios", lambda **_: {"la_1x4": tmp_path / "la.sumocfg"})
    law_path = tmp_path / "law.json"
    law_path.write_text('{"law": "spillback_gp", "spillback_gamma": 0.6}', encoding="utf-8")
    kwargs = {
        "data_dir": data_dir, "result_dir": tmp_path / "results", "staged_scenarios_dir": tmp_path,
        "ext_targets_dir": tmp_path, "workers": 1, "control_law_json": law_path,
        "policies": ("cfcmt_lq_b0_sagp",), "worker_fn": _mock_eval_worker,
    }
    expected = run_eval_closed_loop(**kwargs)["rows"]
    checkpoints = sorted((data_dir / "eval_ckpts_dev_p10_d-1").glob("*.json"))
    assert len(checkpoints) == 2 and all(re.search(r"_[0-9a-f]{12}\.json$", p.name) for p in checkpoints)

    saved = json.loads(checkpoints[0].read_text(encoding="utf-8"))
    saved["row"]["mean_waiting_sec"] = 999.0
    checkpoints[0].write_text(json.dumps(saved), encoding="utf-8")
    assert run_eval_closed_loop(**kwargs)["rows"][0]["mean_waiting_sec"] == 999.0
    saved["metadata"]["p_cv"] = 0.2
    checkpoints[0].write_text(json.dumps(saved), encoding="utf-8")
    assert run_eval_closed_loop(**kwargs)["rows"] == expected

    law_path.write_text('{"law": "spillback_gp", "spillback_gamma": 0.8}', encoding="utf-8")
    run_eval_closed_loop(**kwargs)
    model_path.write_bytes(b"updated model")
    run_eval_closed_loop(**kwargs)
    assert len(list(checkpoints[0].parent.glob("*.json"))) == 6


def test_frozen_rl_hooks_into_virgin_holm_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scenarios = ("la_1x4", "jinan_3x4_real", "jinan_3x4_real_2000", "saltlake_400s_peak")
    monkeypatch.setattr(route_a_pipeline, "resolve_target_scenarios", lambda **_: {s: tmp_path / f"{s}.sumocfg" for s in scenarios})
    monkeypatch.setattr(route_a_pipeline, "target_eval_seeds_for_split", lambda fam, *_a, **_kw: (930101,) if fam == "saltlake" else (920101,))
    data_dir = tmp_path / "data"
    for fname in ("cfcmt_lq_b0.pkl", "cfcmt_lq_fs60m_la.pkl", "cfcmt_lq_fs60m_jinan.pkl", "cfcmt_lq_fs60m_saltlake.pkl"):
        model_path = data_dir / "models/p10_d-1" / fname
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"model")
    law_path = tmp_path / "law.json"
    law_path.write_text(json.dumps({"recommended_universal_sagp_config": {"law": "spillback_gp", "down_queue_weight": 0.75}}), encoding="utf-8")
    matched = [
        {"scenario": scenario, "seed": seed, "policy": policy, "p_cv": 0.10, "mean_waiting_sec": 100.0, "system_vehicle_hours": 180.0}
        for scenario, seed in ((scenarios[0], 920101), (scenarios[1], 920101), (scenarios[3], 930101))
        for policy in ("mplight_cv_ep16", "transfer_mplight_cv_ep2")
    ]
    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_text(json.dumps({"rows": [
        *matched,
        {**matched[0], "seed": 920102},
        {**matched[0], "scenario": "other_la"},
        {**matched[0], "policy": "mplight_cv_ep2"},
        {**matched[0], "p_cv": 0.25},
    ]}), encoding="utf-8")

    # Unconditional virgin control-law-json guard (even for MP-only calls)
    with pytest.raises(ValueError, match="control-law-json"):
        run_eval_closed_loop(
            data_dir=data_dir, result_dir=tmp_path / "results_no_law", staged_scenarios_dir=tmp_path, ext_targets_dir=tmp_path,
            eval_split="virgin", frozen_rl_json=frozen_path, workers=1, policies=("cfcmt_lq_b0_mp", "cons_gp"), worker_fn=_mock_eval_worker,
        )
    # Invalid control-law JSON (e.g. passing frozen RL archive) must fail closed
    with pytest.raises(ValueError, match="Invalid control-law JSON"):
        load_control_law_config(frozen_path)

    summary = run_eval_closed_loop(
        data_dir=data_dir, result_dir=tmp_path / "results", staged_scenarios_dir=tmp_path, ext_targets_dir=tmp_path,
        eval_split="virgin", control_law_json=law_path, frozen_rl_json=frozen_path, workers=1,
        policies=("cfcmt_lq_b0_mp", "cfcmt_lq_fs60m_sagp", "cons_gp", "cons_sagp"), worker_fn=_mock_eval_worker,
    )
    frozen_rows = [row for row in summary["rows"] if "mplight" in row["policy"]]
    assert len(frozen_rows) == len(matched)
    # Family 1 excludes mplight_cv_ep16; Family 2 holds the dedicated 2-comparison ep16 family
    assert "mplight_cv_ep16" not in summary["paired_audits"]["cfcmt_lq_b0_mp"]["comparisons"]
    fam2 = summary["pre_registered_families"]["family2_frozen_rl_ep16_10seed"]["comparisons"]
    assert set(fam2) == {"b0_mp_vs_mplight_cv_ep16", "fs60m_sagp_vs_mplight_cv_ep16"}
    paired_wait = fam2["b0_mp_vs_mplight_cv_ep16"]["mean_waiting_sec"]
    matching_scenarios = {row["scenario"] for row in matched}
    candidate_wait = [row["mean_waiting_sec"] for row in summary["rows"] if row["policy"] == "cfcmt_lq_b0_mp" and row["scenario"] in matching_scenarios]
    assert paired_wait["mean_diff"] == pytest.approx(np.mean(candidate_wait) - 100.0, abs=1e-4)
    assert "holm_p" in paired_wait
    # Family 3 LA precision + non-inferiority is populated
    fam3 = summary["pre_registered_families"]["family3_la_precision"]["comparisons"]
    assert "la_b0_mp_vs_cons_gp" in fam3
    assert "non_inferior_ci95" in fam3["la_b0_mp_vs_cons_sagp"]["mean_waiting_sec"]


def test_preconf_fail_closed_guards_and_pooled_quantiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.tsc_latent_queue_transfer_20261203.cfcmt_lq_model import fit_empirical_bayes_mechanism_adapter
    from experiments.tsc_latent_queue_transfer_20261203.stage0_dev_diagnostic import _pooled_quantiles_from_hist
    from experiments.tsc_latent_queue_transfer_20261203.stats_audit import (
        summarize_experiment_c_draws,
        summarize_experiment_d_penetration,
    )

    # 1. NaN p_cv in frozen RL archive must fail closed
    nan_rl = tmp_path / "nan_rl.json"
    nan_rl.write_text('{"rows": [{"scenario": "la_1x4", "seed": 920101, "policy": "mplight_cv_ep16", "p_cv": NaN, "mean_waiting_sec": 10.0, "system_vehicle_hours": 20.0}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite p_cv"):
        route_a_pipeline._load_frozen_rl_rows(nan_rl, eval_cells={("la_1x4", 920101)}, p_cv=0.10)

    # 2. Strict seed provenance: missing seed_ids, subset seeds, and fractional seeds must fail closed
    ds = _make_synthetic_dataset(n_rows=40, domains=("hangzhou",), seeds=(2027, 3037), rng_seed=7)
    route_a_pipeline._validate_dataset_schema(ds, context="ok", expected_seeds=(2027, 3037))
    ds_no_seeds = {k: v for k, v in ds.items() if k != "seed_ids"}
    with pytest.raises(ValueError, match="missing required 'seed_ids'"):
        route_a_pipeline._validate_dataset_schema(ds_no_seeds, context="no_seeds", expected_seeds=(2027, 3037))
    ds_subset = {**ds, "seed_ids": np.full(40, 2027, dtype=np.int32)}
    with pytest.raises(ValueError, match="seed_ids mismatch"):
        route_a_pipeline._validate_dataset_schema(ds_subset, context="subset", expected_seeds=(2027, 3037))
    ds_frac = {**ds, "seed_ids": np.where(np.arange(40) % 2 == 0, 2027.9, 3037.0)}
    with pytest.raises(ValueError, match="non-integer seed_ids"):
        route_a_pipeline._validate_dataset_schema(ds_frac, context="frac", expected_seeds=(2027, 3037))

    # 3. Runtime SUMO mismatch must NEVER be swallowed even with all checkpoints present
    import cf_h2o.sumo_runtime as sr
    monkeypatch.setattr(sr, "load_libsumo", lambda: (_ for _ in ()).throw(RuntimeError("libsumo version mismatch: expected '1.22.0', found '1.25.0'")))
    with pytest.raises(RuntimeError, match="version mismatch"):
        route_a_pipeline._detect_runtime_sumo_version()

    # 4. Stage-0 pooled histogram percentiles & exact max (never mean of per-seed percentiles/max)
    s1 = np.zeros(100, dtype=np.float64)
    s2 = np.concatenate([np.full(85, 20.0), np.full(14, 65.0), np.array([100.0])])
    h1 = np.bincount(np.clip(np.rint(s1 * 10.0).astype(np.int64), 0, 1000), minlength=1001)
    h2 = np.bincount(np.clip(np.rint(s2 * 10.0).astype(np.int64), 0, 1000), minlength=1001)
    q_pooled = _pooled_quantiles_from_hist(h1 + h2, pooled_max=max(float(s1.max()), float(s2.max())))
    assert q_pooled["max"] == pytest.approx(100.0)
    assert q_pooled["p95"] == pytest.approx(65.0)
    assert q_pooled["p50"] == pytest.approx(0.0)

    # 4b. Confirmation contract guards fail closed on wrong seed count / missing frozen RL
    with pytest.raises(ValueError, match="expanded_virgin_count=20"):
        route_a_pipeline._validate_confirmation_contract(
            confirmation_mode="main_20seed",
            eval_split="virgin",
            p_cv=0.10,
            adapt_draw_index=-1,
            expanded_virgin_count=10,
            control_law_json=tmp_path / "law.json",
            sagp_cfg=route_a_pipeline.UNIVERSAL_LAW_SPECS["sagp_strong"],
            frozen_rl_json=tmp_path / "rl.json",
        )
    with pytest.raises(ValueError, match="frozen-rl-json"):
        route_a_pipeline._validate_confirmation_contract(
            confirmation_mode="main_20seed",
            eval_split="virgin",
            p_cv=0.10,
            adapt_draw_index=-1,
            expanded_virgin_count=20,
            control_law_json=tmp_path / "law.json",
            sagp_cfg=route_a_pipeline.UNIVERSAL_LAW_SPECS["sagp_strong"],
            frozen_rl_json=None,
        )

    # 5. OOF best candidate tracks true fitted best (never falsely tied to prior) and rejects zero-gain tiny-MSE fits
    anc = np.zeros(20, dtype=np.float64)
    d_zero = np.array([1e-7, -1e-7] * 10, dtype=np.float64)
    y_tiny = np.array([1e-7, -1e-7] * 10, dtype=np.float64) + 1e-7 * np.array([1.0] * 10 + [-1.0] * 10)
    adp = fit_empirical_bayes_mechanism_adapter(
        mechanism="moving",
        y_true=y_tiny,
        anchor=anc,
        delta_src=d_zero,
        lb=np.full(20, -1.0),
        ub=np.ones(20),
        group_ids=np.array([5057] * 10 + [6067] * 10),
        shrinkage_grid=(10.0,),
        min_rel_oof_improvement=0.05,
    )
    assert adp.a == pytest.approx(1.0) and adp.b == pytest.approx(0.0)
    assert adp.oof_mse_best_candidate is not None
    assert adp.oof_mse_best_candidate > adp.oof_mse_before
    # Verify worse fitted candidate logs true fitted OOF MSE (> prior), not tied to prior
    y_worse = np.array([1.0] * 10 + [-1.0] * 10, dtype=np.float64)
    adp_worse = fit_empirical_bayes_mechanism_adapter(
        mechanism="moving",
        y_true=y_worse,
        anchor=np.zeros(20),
        delta_src=np.zeros(20),
        lb=np.full(20, -10.0),
        ub=np.full(20, 10.0),
        group_ids=np.array([5057] * 10 + [6067] * 10),
        shrinkage_grid=(0.1,),
        min_rel_oof_improvement=0.05,
    )
    assert adp_worse.a == pytest.approx(1.0) and adp_worse.b == pytest.approx(0.0)
    assert adp_worse.oof_mse_best_candidate is not None
    assert adp_worse.oof_mse_best_candidate > adp_worse.oof_mse_before

    # 6. Experiment C & D aggregators
    draw_summ = {
        d: {
            "city_tables": {
                "equal_weight_3city": {
                    "cfcmt_lq_fs30m_mp": {"mean_waiting_sec": 130.0 + d, "system_vehicle_hours": 450.0 + d, "completion_ratio": 0.90},
                },
                "by_city": {c: {"cfcmt_lq_fs30m_mp": {"mean_waiting_sec": 130.0 + d}} for c in ("la", "jinan", "saltlake")},
            },
            "rows": [{"policy": "cfcmt_lq_fs30m_mp", "completion_ratio": 0.90}],
        }
        for d in (0, 1, 2)
    }
    b0_ref = {"city_tables": {"equal_weight_3city": {"cfcmt_lq_b0_mp": {"mean_waiting_sec": 132.0}}}}
    c_out = summarize_experiment_c_draws(draw_summ, b0_reference_summary=b0_ref, policies=("cfcmt_lq_fs30m_mp",))
    assert c_out["by_policy"]["cfcmt_lq_fs30m_mp"]["collapse_draws"] == 0
    assert c_out["by_policy"]["cfcmt_lq_fs30m_mp"]["across_draw_mean_wait_s"] == pytest.approx(131.0)
    assert c_out["by_policy"]["cfcmt_lq_fs30m_mp"]["delta_vs_b0_wait_s"] == pytest.approx(-1.0)
    d_out = summarize_experiment_d_penetration(
        {
            0.05: {**draw_summ[0], "eval_split": "virgin", "p_cv": 0.05},
            0.10: {**draw_summ[1], "eval_split": "virgin", "p_cv": 0.10},
        }
    )
    assert d_out["p_cv_grid"] == [0.05, 0.1]

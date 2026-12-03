"""Statistical audit & Markdown report generator for Route-A CFCMT-LQ.

Matches `paper/CFCMT_TITS_PartialCV_20261119/figure_source/paired_comparisons.py`:
- Exact 3-city equal-weight two-panel paired block sign-flip test (`la+jinan` & `saltlake`).
- Step-down Holm-Bonferroni multiplicity correction across baseline comparators.
- 10,000-draw paired block bootstrap 95% confidence intervals (`rng_seed=20261119`).
- City-wise / scenario-wise summary table builder and compact `version_report.md` renderer.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_METRICS: tuple[str, ...] = ("mean_waiting_sec", "system_vehicle_hours")
ALL_SUMMARY_METRICS: tuple[str, ...] = (
    "mean_waiting_sec",
    "system_vehicle_hours",
    "completion_ratio",
)
CITY_ORDER: tuple[str, ...] = ("la", "jinan", "saltlake")


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return step-down Holm-Bonferroni adjusted p-values in original order."""
    p_arr = np.asarray(p_values, dtype=np.float64).ravel()
    if p_arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    multipliers = np.arange(p_arr.size, 0, -1, dtype=np.float64)
    adjusted = np.empty_like(p_arr)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p_arr[order] * multipliers))
    return adjusted


def paired_block_sign_flip_and_bootstrap(
    panel_blocks: Sequence[np.ndarray],
    *,
    n_bootstrap: int = 10_000,
    rng_seed: int = 20261119,
    max_exact_total_seeds: int = 20,
    mc_sign_flips: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute paired block mean, 95% block bootstrap CI, and exact two-sided sign-flip p-value.

    Each block in `panel_blocks` has shape `(n_seeds_k, n_metrics)` and contributes
    additively to the equal-city weighted difference (`sum_k block_k.mean(axis=0)`).
    """
    blocks = [np.atleast_2d(np.asarray(b, dtype=np.float64)) for b in panel_blocks]
    if not blocks:
        raise ValueError("panel_blocks must be non-empty.")
    n_metrics = blocks[0].shape[1]
    for b in blocks:
        if b.shape[0] < 1 or b.shape[1] != n_metrics:
            raise ValueError(f"Inconsistent block shape {b.shape}, expected (*, {n_metrics}).")
        if not np.all(np.isfinite(b)):
            raise ValueError("Paired sign-flip blocks must contain only finite values.")

    means = np.sum([b.mean(axis=0) for b in blocks], axis=0)

    rng = np.random.default_rng(int(rng_seed))
    boot_draws = np.zeros((int(n_bootstrap), n_metrics), dtype=np.float64)
    for b in blocks:
        idx = rng.integers(b.shape[0], size=(int(n_bootstrap), b.shape[0]))
        boot_draws += b[idx].mean(axis=1)
    intervals = np.quantile(boot_draws, [0.025, 0.975], axis=0).T

    total_seeds = sum(b.shape[0] for b in blocks)
    # Use the reference's sum scale while preserving equal block weight for unequal sizes.
    mean_block_size = total_seeds / len(blocks)
    sign_blocks = [b * (mean_block_size / b.shape[0]) for b in blocks]
    observed = np.abs(np.sum([b.sum(axis=0) for b in sign_blocks], axis=0))
    tol = 1e-8

    if total_seeds <= int(max_exact_total_seeds):
        if len(sign_blocks) == 2:
            s0 = np.array(list(product((-1.0, 1.0), repeat=sign_blocks[0].shape[0])), dtype=np.float64)
            s1 = np.array(list(product((-1.0, 1.0), repeat=sign_blocks[1].shape[0])), dtype=np.float64)
            f0 = s0 @ sign_blocks[0]
            f1 = s1 @ sign_blocks[1]
            totals = np.abs(f0[:, None, :] + f1[None, :, :])
            raw_p = np.mean(totals >= observed[None, None, :] - tol, axis=(0, 1))
        else:
            acc = np.zeros((1, n_metrics), dtype=np.float64)
            for b in sign_blocks:
                sb = np.array(list(product((-1.0, 1.0), repeat=b.shape[0])), dtype=np.float64)
                fb = sb @ b
                acc = (acc[:, None, :] + fb[None, :, :]).reshape(-1, n_metrics)
            raw_p = np.mean(np.abs(acc) >= observed[None, :] - tol, axis=0)
    else:
        mc_rng = np.random.default_rng(int(rng_seed) + 17)
        mc_totals = np.zeros((int(mc_sign_flips), n_metrics), dtype=np.float64)
        for b in sign_blocks:
            signs = mc_rng.choice((-1.0, 1.0), size=(int(mc_sign_flips), b.shape[0]))
            mc_totals += signs @ b
        hits = np.sum(np.abs(mc_totals) >= observed[None, :] - tol, axis=0)
        raw_p = (hits + 1.0) / (float(mc_sign_flips) + 1.0)

    return means, intervals, np.asarray(raw_p, dtype=np.float64)


def build_city_summary_tables(
    rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = ALL_SUMMARY_METRICS,
) -> dict[str, Any]:
    """Build per-scenario, per-city, and 3-city equal-weight summary tables."""
    by_scen_pol: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_city_pol_seed: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    policies_seen: list[str] = []

    for r in rows:
        scen = str(r["scenario"])
        fam = str(r["family"])
        pol = str(r["policy"])
        seed = int(r["seed"])
        if pol not in policies_seen:
            policies_seen.append(pol)
        by_scen_pol[scen][pol].append(r)
        by_city_pol_seed[(fam, pol, seed)].append(r)

    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
        out: dict[str, float | int] = {"n_cells": len(items)}
        for m in metrics:
            vals = [float(x[m]) for x in items if m in x]
            out[m] = round(float(np.mean(vals)), 4) if vals else 0.0
        if any("collision_incidents" in x for x in items):
            out["collision_incidents"] = int(sum(int(x.get("collision_incidents", 0)) for x in items))
        if any("starting_teleports" in x for x in items):
            out["starting_teleports"] = int(sum(int(x.get("starting_teleports", 0)) for x in items))
        return out

    by_scenario: dict[str, dict[str, Any]] = {
        scen: {pol: _agg(cells) for pol, cells in sorted(pmap.items())}
        for scen, pmap in sorted(by_scen_pol.items())
    }

    # City mean: equal-weight across scenarios within each seed, then mean across seeds
    by_city: dict[str, dict[str, Any]] = {}
    fams_present = sorted({k[0] for k in by_city_pol_seed})
    for fam in fams_present:
        by_city[fam] = {}
        for pol in policies_seen:
            seed_keys = sorted(s for (f, p, s) in by_city_pol_seed if f == fam and p == pol)
            if not seed_keys:
                continue
            seed_recs = [_agg(by_city_pol_seed[(fam, pol, s)]) for s in seed_keys]
            rec: dict[str, float | int] = {"n_seeds": len(seed_keys)}
            for m in metrics:
                rec[m] = round(float(np.mean([sr[m] for sr in seed_recs])), 4)
            rec["collision_incidents"] = int(
                sum(int(sr.get("collision_incidents", 0)) for sr in seed_recs)
            )
            by_city[fam][pol] = rec

    equal_weight_3city: dict[str, dict[str, float | int]] = {}
    active_cities = [c for c in CITY_ORDER if c in by_city]
    for pol in policies_seen:
        if active_cities and all(pol in by_city[c] for c in active_cities):
            eq_rec: dict[str, float | int] = {"n_cities": len(active_cities)}
            for m in metrics:
                eq_rec[m] = round(
                    float(np.mean([by_city[c][pol][m] for c in active_cities])), 4
                )
            eq_rec["collision_incidents"] = int(
                sum(int(by_city[c][pol].get("collision_incidents", 0)) for c in active_cities)
            )
            equal_weight_3city[pol] = eq_rec

    return {
        "policies": policies_seen,
        "cities_present": active_cities,
        "by_scenario": by_scenario,
        "by_city": by_city,
        "equal_weight_3city": equal_weight_3city,
    }


def paired_three_city_audit(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_policy: str,
    comparator_policies: Sequence[str],
    metrics: Sequence[str] = DEFAULT_METRICS,
    n_bootstrap: int = 10_000,
    rng_seed: int = 20261119,
) -> dict[str, Any]:
    """Audit matched scenario cells with paired sign flips, block bootstrap, and Holm adjustment."""
    by_key: dict[tuple[str, str, int], list[tuple[str, list[float]]]] = defaultdict(list)
    for r in rows:
        key = (str(r["family"]), str(r["policy"]), int(r["seed"]))
        by_key[key].append((str(r.get("scenario", "")), [float(r[m]) for m in metrics]))
    city_seed_scenarios = {k: {scenario for scenario, _ in v} for k, v in by_key.items()}

    cand_seeds = {
        c: sorted(s for (f, p, s) in by_key if f == c and p == candidate_policy)
        for c in CITY_ORDER
    }
    present_cities = [c for c in CITY_ORDER if cand_seeds[c]]
    if not present_cities:
        return {"candidate": candidate_policy, "metrics": list(metrics), "comparisons": {}}

    comparisons: dict[str, dict[str, Any]] = {}
    valid_comps: list[str] = []

    for comp in comparator_policies:
        if comp == candidate_policy:
            continue
        common_seeds: dict[str, list[int]] = {c: [] for c in present_cities}
        paired_means: dict[tuple[str, str, int], np.ndarray] = {}
        for city in present_cities:
            for seed in cand_seeds[city]:
                cand_key = (city, candidate_policy, seed)
                comp_key = (city, comp, seed)
                scenarios = city_seed_scenarios[cand_key].intersection(
                    city_seed_scenarios.get(comp_key, ())
                )
                if not scenarios:
                    continue
                common_seeds[city].append(seed)
                for key in (cand_key, comp_key):
                    paired_means[key] = np.mean(
                        [values for scenario, values in by_key[key] if scenario in scenarios], axis=0
                    )
        if any(len(common_seeds[c]) == 0 for c in present_cities):
            continue

        n_c = float(len(present_cities))
        if set(present_cities) == set(CITY_ORDER):
            la_set = set(common_seeds["la"])
            jn_set = set(common_seeds["jinan"])
            shared_lj = sorted(la_set & jn_set)
            only_la = sorted(la_set - jn_set)
            only_jn = sorted(jn_set - la_set)
            if shared_lj and not only_la and not only_jn:
                panel_1 = np.array(
                    [
                        (
                            paired_means[("la", candidate_policy, s)]
                            - paired_means[("la", comp, s)]
                            + paired_means[("jinan", candidate_policy, s)]
                            - paired_means[("jinan", comp, s)]
                        )
                        / 3.0
                        for s in shared_lj
                    ],
                    dtype=np.float64,
                )
                panel_2 = np.array(
                    [
                        (
                            paired_means[("saltlake", candidate_policy, s)]
                            - paired_means[("saltlake", comp, s)]
                        )
                        / 3.0
                        for s in common_seeds["saltlake"]
                    ],
                    dtype=np.float64,
                )
                blocks = [panel_1, panel_2]
            elif shared_lj:
                # Preserve exact shared-seed pairing between LA and Jinan even under partial ledgers
                la_n = float(len(common_seeds["la"]))
                jn_n = float(len(common_seeds["jinan"]))
                blocks = [
                    np.array(
                        [
                            (paired_means[("la", candidate_policy, s)] - paired_means[("la", comp, s)])
                            * (len(shared_lj) / (3.0 * la_n))
                            + (paired_means[("jinan", candidate_policy, s)] - paired_means[("jinan", comp, s)])
                            * (len(shared_lj) / (3.0 * jn_n))
                            for s in shared_lj
                        ],
                        dtype=np.float64,
                    )
                ]
                if only_la:
                    blocks.append(
                        np.array(
                            [
                                (paired_means[("la", candidate_policy, s)] - paired_means[("la", comp, s)])
                                * (len(only_la) / (3.0 * la_n))
                                for s in only_la
                            ],
                            dtype=np.float64,
                        )
                    )
                if only_jn:
                    blocks.append(
                        np.array(
                            [
                                (paired_means[("jinan", candidate_policy, s)] - paired_means[("jinan", comp, s)])
                                * (len(only_jn) / (3.0 * jn_n))
                                for s in only_jn
                            ],
                            dtype=np.float64,
                        )
                    )
                blocks.append(
                    np.array(
                        [
                            (
                                paired_means[("saltlake", candidate_policy, s)]
                                - paired_means[("saltlake", comp, s)]
                            )
                            / 3.0
                            for s in common_seeds["saltlake"]
                        ],
                        dtype=np.float64,
                    )
                )
            else:
                blocks = [
                    np.array(
                        [
                            (
                                paired_means[(c, candidate_policy, s)]
                                - paired_means[(c, comp, s)]
                            )
                            / n_c
                            for s in common_seeds[c]
                        ],
                        dtype=np.float64,
                    )
                    for c in present_cities
                ]
        else:
            blocks = [
                np.array(
                    [
                        (
                            paired_means[(c, candidate_policy, s)]
                            - paired_means[(c, comp, s)]
                        )
                        / n_c
                        for s in common_seeds[c]
                    ],
                    dtype=np.float64,
                )
                for c in present_cities
            ]

        means, intervals, raw_p = paired_block_sign_flip_and_bootstrap(
            blocks, n_bootstrap=n_bootstrap, rng_seed=rng_seed
        )
        valid_comps.append(comp)
        comparisons[comp] = {
            m: {
                "mean_diff": round(float(means[i]), 4),
                "ci95": [round(float(intervals[i, 0]), 4), round(float(intervals[i, 1]), 4)],
                "raw_p": float(raw_p[i]),
            }
            for i, m in enumerate(metrics)
        }

    for m in metrics:
        raw_ps = np.array([comparisons[c][m]["raw_p"] for c in valid_comps], dtype=np.float64)
        adj_ps = holm_bonferroni(raw_ps)
        for comp, hp in zip(valid_comps, adj_ps):
            comparisons[comp][m]["holm_p"] = float(hp)

    return {
        "candidate": candidate_policy,
        "cities": present_cities,
        "metrics": list(metrics),
        "n_bootstrap": int(n_bootstrap),
        "comparisons": comparisons,
    }


def render_version_report_md(
    *,
    title: str,
    metadata: Mapping[str, Any],
    city_tables: Mapping[str, Any],
    paired_audits: Mapping[str, Mapping[str, Any]] | None = None,
    offline_audit: Mapping[str, Any] | None = None,
) -> str:
    """Render concise Markdown `version_report.md` (`< 25 KB`) for `--result-dir`."""
    lines: list[str] = [f"# {title}", ""]
    for k, v in metadata.items():
        lines.append(f"- **{k}**: `{v}`")

    eq3 = city_tables.get("equal_weight_3city", {})
    by_city = city_tables.get("by_city", {})
    if eq3:
        lines.extend(
            [
                "",
                "## 3-City Equal-Weight Closed-Loop Summary",
                "",
                "| Policy | 3-City Wait (s) | 3-City Veh-Hours | Completion | LA Wait | Jinan Wait | SaltLake Wait | Collisions |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pol, rec in eq3.items():
            c_waits = [
                f"{by_city[c][pol]['mean_waiting_sec']:.2f}"
                if c in by_city and pol in by_city[c]
                else "—"
                for c in CITY_ORDER
            ]
            lines.append(
                f"| `{pol}` | {rec['mean_waiting_sec']:.2f} | {rec['system_vehicle_hours']:.2f} "
                f"| {rec['completion_ratio']:.4f} | {c_waits[0]} | {c_waits[1]} | {c_waits[2]} "
                f"| {rec.get('collision_incidents', 0)} |"
            )

    if paired_audits:
        for label, audit in paired_audits.items():
            comps = audit.get("comparisons", {})
            if not comps:
                continue
            lines.extend(
                [
                    "",
                    f"## Paired 3-City Block Sign-Flip Audit: `{label}` (candidate minus baseline; negative = better)",
                    "",
                    "| Baseline | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |",
                    "| :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for comp, mmap in comps.items():
                w = mmap.get("mean_waiting_sec")
                v = mmap.get("system_vehicle_hours")
                w_str = (
                    f"{w['mean_diff']:+.2f} [{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}]"
                    if w
                    else "—"
                )
                wp_str = f"{w['holm_p']:.4g}" if w else "—"
                v_str = (
                    f"{v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
                    if v
                    else "—"
                )
                vp_str = f"{v['holm_p']:.4g}" if v else "—"
                lines.append(f"| `{comp}` | {w_str} | {wp_str} | {v_str} | {vp_str} |")

    if offline_audit:
        lines.extend(["", "## Offline Mechanism RMSE Summary (`q_eff` / `down_occ`)", ""])
        lines.append("| Family | Model | `q_eff` RMSE | `down_occ` RMSE | `halted` RMSE |")
        lines.append("| :--- | :--- | ---: | ---: | ---: |")
        for fam, m_map in sorted(offline_audit.get("by_family", {}).items()):
            for mname, mvals in sorted(m_map.items()):
                lines.append(
                    f"| `{fam}` | `{mname}` | {mvals.get('q_eff_rmse', 0.0):.3f} "
                    f"| {mvals.get('down_occ_rmse', 0.0):.3f} | {mvals.get('halted_rmse', 0.0):.3f} |"
                )

    return "\n".join(lines) + "\n"

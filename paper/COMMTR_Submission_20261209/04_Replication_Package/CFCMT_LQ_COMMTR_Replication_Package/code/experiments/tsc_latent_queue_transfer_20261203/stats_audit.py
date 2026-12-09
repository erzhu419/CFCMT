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


def paired_family_audit(
    rows: Sequence[Mapping[str, Any]],
    *,
    pair_specs: Sequence[tuple[str, str, str]],
    cities: Sequence[str] = CITY_ORDER,
    metrics: Sequence[str] = DEFAULT_METRICS,
    n_bootstrap: int = 10_000,
    rng_seed: int = 20261119,
    non_inferiority_margin: float | None = None,
    non_inferiority_labels: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Run one joint Holm-Bonferroni family over explicit `(label, candidate, comparator)` pairs."""
    target_cities = [c for c in cities if c in CITY_ORDER]
    if not target_cities:
        return {"cities": [], "metrics": list(metrics), "comparisons": {}}

    by_key: dict[tuple[str, str, int], list[tuple[str, list[float]]]] = defaultdict(list)
    for r in rows:
        fam = str(r["family"])
        if fam not in target_cities:
            continue
        key = (fam, str(r["policy"]), int(r["seed"]))
        by_key[key].append((str(r.get("scenario", "")), [float(r[m]) for m in metrics]))
    city_seed_scenarios = {k: {scenario for scenario, _ in v} for k, v in by_key.items()}

    comparisons: dict[str, dict[str, Any]] = {}
    valid_labels: list[str] = []

    for label, cand, comp in pair_specs:
        if cand == comp:
            continue
        common_seeds: dict[str, list[int]] = {c: [] for c in target_cities}
        paired_means: dict[tuple[str, str, int], np.ndarray] = {}
        for city in target_cities:
            cand_city_seeds = sorted(s for (f, p, s) in by_key if f == city and p == cand)
            for seed in cand_city_seeds:
                cand_key = (city, cand, seed)
                comp_key = (city, comp, seed)
                scenarios = city_seed_scenarios[cand_key].intersection(
                    city_seed_scenarios.get(comp_key, ())
                )
                if not scenarios:
                    continue
                common_seeds[city].append(seed)
                for key in (cand_key, comp_key):
                    paired_means[key] = np.mean(
                        [values for scenario, values in by_key[key] if scenario in scenarios],
                        axis=0,
                    )
        if any(len(common_seeds[c]) == 0 for c in target_cities):
            continue

        n_c = float(len(target_cities))
        if set(target_cities) == set(CITY_ORDER):
            la_set = set(common_seeds["la"])
            jn_set = set(common_seeds["jinan"])
            shared_lj = sorted(la_set & jn_set)
            only_la = sorted(la_set - jn_set)
            only_jn = sorted(jn_set - la_set)
            if shared_lj and not only_la and not only_jn:
                blocks = [
                    np.array(
                        [
                            (
                                paired_means[("la", cand, s)]
                                - paired_means[("la", comp, s)]
                                + paired_means[("jinan", cand, s)]
                                - paired_means[("jinan", comp, s)]
                            )
                            / 3.0
                            for s in shared_lj
                        ],
                        dtype=np.float64,
                    ),
                    np.array(
                        [
                            (paired_means[("saltlake", cand, s)] - paired_means[("saltlake", comp, s)])
                            / 3.0
                            for s in common_seeds["saltlake"]
                        ],
                        dtype=np.float64,
                    ),
                ]
            else:
                blocks = [
                    np.array(
                        [
                            (paired_means[(c, cand, s)] - paired_means[(c, comp, s)]) / n_c
                            for s in common_seeds[c]
                        ],
                        dtype=np.float64,
                    )
                    for c in target_cities
                ]
        else:
            blocks = [
                np.array(
                    [
                        (paired_means[(c, cand, s)] - paired_means[(c, comp, s)]) / n_c
                        for s in common_seeds[c]
                    ],
                    dtype=np.float64,
                )
                for c in target_cities
            ]

        means, intervals, raw_p = paired_block_sign_flip_and_bootstrap(
            blocks, n_bootstrap=n_bootstrap, rng_seed=rng_seed
        )
        valid_labels.append(label)
        entry: dict[str, Any] = {
            "candidate": cand,
            "comparator": comp,
            "n_paired_seeds": {c: len(common_seeds[c]) for c in target_cities},
        }
        for i, m in enumerate(metrics):
            m_rec: dict[str, Any] = {
                "mean_diff": round(float(means[i]), 4),
                "ci95": [round(float(intervals[i, 0]), 4), round(float(intervals[i, 1]), 4)],
                "raw_p": float(raw_p[i]),
            }
            if (
                non_inferiority_margin is not None
                and m == "mean_waiting_sec"
                and (non_inferiority_labels is None or label in non_inferiority_labels)
            ):
                m_rec["non_inferiority_margin"] = float(non_inferiority_margin)
                m_rec["non_inferior_ci95"] = bool(float(intervals[i, 1]) <= float(non_inferiority_margin))
            entry[m] = m_rec
        comparisons[label] = entry

    for m in metrics:
        raw_ps = np.array([comparisons[lbl][m]["raw_p"] for lbl in valid_labels], dtype=np.float64)
        adj_ps = holm_bonferroni(raw_ps)
        for lbl, hp in zip(valid_labels, adj_ps):
            comparisons[lbl][m]["holm_p"] = float(hp)

    return {
        "cities": target_cities,
        "metrics": list(metrics),
        "n_bootstrap": int(n_bootstrap),
        "comparisons": comparisons,
    }


PRIMARY_FAMILY1_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("b0_mp_vs_cons_gp", "cfcmt_lq_b0_mp", "cons_gp"),
    ("b0_mp_vs_maxred_cons_gp", "cfcmt_lq_b0_mp", "maxred_cons_gp"),
    ("b0_mp_vs_cons_mp", "cfcmt_lq_b0_mp", "cons_mp"),
    ("b0_mp_vs_cons_sagp", "cfcmt_lq_b0_mp", "cons_sagp"),
    ("b0_mp_vs_dense_mp", "cfcmt_lq_b0_mp", "dense_h2o_lq_b0_mp"),
    ("b0_mp_vs_deconf_dense_mp", "cfcmt_lq_b0_mp", "deconf_dense_h2o_lq_b0_mp"),
    ("b0_mp_vs_target_only_mp", "cfcmt_lq_b0_mp", "target_only_lq_fs30m_mp"),
    ("b0_mp_vs_source_placebo_mp", "cfcmt_lq_b0_mp", "source_placebo_lq_b0_mp"),
)

FAMILY2_FROZEN_RL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("b0_mp_vs_mplight_cv_ep16", "cfcmt_lq_b0_mp", "mplight_cv_ep16"),
    ("fs60m_sagp_vs_mplight_cv_ep16", "cfcmt_lq_fs60m_sagp", "mplight_cv_ep16"),
)

FAMILY3_LA_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("la_b0_mp_vs_cons_gp", "cfcmt_lq_b0_mp", "cons_gp"),
    ("la_b0_mp_vs_cons_mp", "cfcmt_lq_b0_mp", "cons_mp"),
    ("la_b0_mp_vs_deconf_dense_mp", "cfcmt_lq_b0_mp", "deconf_dense_h2o_lq_b0_mp"),
    ("la_b0_mp_vs_source_placebo_mp", "cfcmt_lq_b0_mp", "source_placebo_lq_b0_mp"),
    ("la_b0_mp_vs_cons_sagp", "cfcmt_lq_b0_mp", "cons_sagp"),
    ("la_fs60m_sagp_vs_cons_sagp", "cfcmt_lq_fs60m_sagp", "cons_sagp"),
)

LEGACY_BENCHMARK_SEEDS: frozenset[int] = frozenset(
    list(range(920101, 920111)) + list(range(930101, 930111))
)
UNTOUCHED_REPLICATION_SEEDS: frozenset[int] = frozenset(
    list(range(920111, 920121)) + list(range(930111, 930121))
)


def build_pre_registered_confirmation_audits(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 10_000,
    rng_seed: int = 20261119,
) -> dict[str, Any]:
    """Compute exact pre-registered Holm families and legacy/replication sub-cohort audits."""
    out: dict[str, Any] = {}
    fam1 = paired_family_audit(
        rows,
        pair_specs=PRIMARY_FAMILY1_PAIRS,
        cities=CITY_ORDER,
        n_bootstrap=n_bootstrap,
        rng_seed=rng_seed,
    )
    if fam1["comparisons"]:
        out["family1_primary_3city"] = fam1

    sub_a_rows = [r for r in rows if int(r["seed"]) in LEGACY_BENCHMARK_SEEDS]
    sub_b_rows = [r for r in rows if int(r["seed"]) in UNTOUCHED_REPLICATION_SEEDS]

    if sub_a_rows:
        fam2 = paired_family_audit(
            sub_a_rows,
            pair_specs=FAMILY2_FROZEN_RL_PAIRS,
            cities=CITY_ORDER,
            n_bootstrap=n_bootstrap,
            rng_seed=rng_seed,
        )
        if fam2["comparisons"]:
            out["family2_frozen_rl_ep16_10seed"] = fam2

    fam3 = paired_family_audit(
        rows,
        pair_specs=FAMILY3_LA_PAIRS,
        cities=("la",),
        n_bootstrap=n_bootstrap,
        rng_seed=rng_seed,
        non_inferiority_margin=5.0,
        non_inferiority_labels=frozenset(
            (
                "la_b0_mp_vs_cons_mp",
                "la_b0_mp_vs_source_placebo_mp",
                "la_b0_mp_vs_cons_sagp",
                "la_fs60m_sagp_vs_cons_sagp",
            )
        ),
    )
    if fam3["comparisons"]:
        out["family3_la_precision"] = fam3

    if sub_a_rows and sub_b_rows:
        out["subcohort_a_legacy_10seed"] = {
            "city_tables": build_city_summary_tables(sub_a_rows),
            "family1_primary_3city": paired_family_audit(
                sub_a_rows,
                pair_specs=PRIMARY_FAMILY1_PAIRS,
                cities=CITY_ORDER,
                n_bootstrap=n_bootstrap,
                rng_seed=rng_seed,
            ),
        }
        out["subcohort_b_untouched_replication_10seed"] = {
            "city_tables": build_city_summary_tables(sub_b_rows),
            "family1_primary_3city": paired_family_audit(
                sub_b_rows,
                pair_specs=PRIMARY_FAMILY1_PAIRS,
                cities=CITY_ORDER,
                n_bootstrap=n_bootstrap,
                rng_seed=rng_seed,
            ),
        }
    return out


def summarize_experiment_c_draws(
    draw_summaries: Mapping[int, Mapping[str, Any]],
    *,
    b0_reference_summary: Mapping[str, Any] | None = None,
    policies: Sequence[str] = (
        "cfcmt_lq_fs30m_mp",
        "cfcmt_lq_fs60m_sagp",
        "target_only_lq_fs30m_mp",
        "target_only_lq_fs30m_sagp",
    ),
    collapse_completion_threshold: float = 0.50,
) -> dict[str, Any]:
    """Summarize nested Y_{s,d} across independent adaptation draws without pooling as independent seeds."""
    b0_eq3 = (
        b0_reference_summary.get("city_tables", {}).get("equal_weight_3city", {})
        if b0_reference_summary
        else {}
    )
    b0_map = {
        "cfcmt_lq_fs30m_mp": "cfcmt_lq_b0_mp",
        "cfcmt_lq_fs60m_sagp": "cfcmt_lq_b0_sagp",
        "target_only_lq_fs30m_mp": "cfcmt_lq_b0_mp",
        "target_only_lq_fs30m_sagp": "cfcmt_lq_b0_sagp",
    }
    by_policy: dict[str, Any] = {}
    draw_ids = sorted(int(d) for d in draw_summaries)
    if not draw_ids or any(d not in (0, 1, 2) for d in draw_ids):
        raise ValueError(f"Experiment C requires draw indices in {{0, 1, 2}}, got {draw_ids}")
    for d in draw_ids:
        summ = draw_summaries[d]
        if not summ.get("rows"):
            raise ValueError(f"Experiment C draw {d} summary contains zero cell rows.")
    for pol in policies:
        per_draw: dict[str, Any] = {}
        waits: list[float] = []
        vehs: list[float] = []
        comps: list[float] = []
        draw_collapses = 0
        for d in draw_ids:
            summ = draw_summaries[d]
            eq3 = summ.get("city_tables", {}).get("equal_weight_3city", {})
            by_city = summ.get("city_tables", {}).get("by_city", {})
            if pol not in eq3:
                continue
            pol_rows = [r for r in summ.get("rows", []) if str(r["policy"]) == pol]
            min_cell_comp = min((float(r.get("completion_ratio", 1.0)) for r in pol_rows), default=1.0)
            collapsed = any(float(r.get("completion_ratio", 1.0)) < collapse_completion_threshold for r in pol_rows)
            if collapsed:
                draw_collapses += 1
            rec = eq3[pol]
            waits.append(float(rec["mean_waiting_sec"]))
            vehs.append(float(rec["system_vehicle_hours"]))
            comps.append(float(rec["completion_ratio"]))
            per_draw[f"d{d}"] = {
                "mean_waiting_sec": round(float(rec["mean_waiting_sec"]), 4),
                "system_vehicle_hours": round(float(rec["system_vehicle_hours"]), 4),
                "completion_ratio": round(float(rec["completion_ratio"]), 4),
                "min_cell_completion": round(min_cell_comp, 4),
                "collapsed": bool(collapsed),
                "by_city_wait": {
                    c: round(float(by_city[c][pol]["mean_waiting_sec"]), 4)
                    for c in CITY_ORDER
                    if c in by_city and pol in by_city[c]
                },
            }
        if not waits:
            continue
        ref_pol = b0_map.get(pol)
        b0_wait = float(b0_eq3[ref_pol]["mean_waiting_sec"]) if ref_pol and ref_pol in b0_eq3 else None
        by_policy[pol] = {
            "n_draws": len(waits),
            "across_draw_mean_wait_s": round(float(np.mean(waits)), 4),
            "between_draw_sd_wait_s": round(float(np.std(waits, ddof=1)) if len(waits) > 1 else 0.0, 4),
            "worst_draw_wait_s": round(float(np.max(waits)), 4),
            "across_draw_mean_veh_h": round(float(np.mean(vehs)), 4),
            "between_draw_sd_veh_h": round(float(np.std(vehs, ddof=1)) if len(vehs) > 1 else 0.0, 4),
            "worst_draw_completion": round(float(np.min(comps)), 4),
            "collapse_draws": int(draw_collapses),
            "b0_reference_policy": ref_pol,
            "b0_reference_wait_s": round(b0_wait, 4) if b0_wait is not None else None,
            "delta_vs_b0_wait_s": round(float(np.mean(waits)) - b0_wait, 4) if b0_wait is not None else None,
            "per_draw": per_draw,
        }
    return {
        "experiment": "experiment_c_independent_adaptation_draws",
        "draws": draw_ids,
        "collapse_completion_threshold": float(collapse_completion_threshold),
        "by_policy": by_policy,
    }


def render_experiment_c_report_md(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Experiment C: Three Independent Adaptation Draws (`d = 0, 1, 2`, Nested `Y_{s,d}`)",
        "",
        f"- **Draws**: `{summary['draws']}`",
        f"- **Collapse Threshold**: `completion_ratio < {summary['collapse_completion_threshold']:.2f}`",
        "",
        "| Policy | Mean Wait (s) | Between-Draw SD (s) | Worst-Draw Wait (s) | Delta vs B=0 (s) | Collapse Draws | d0 Wait | d1 Wait | d2 Wait |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol, rec in summary.get("by_policy", {}).items():
        pd = rec["per_draw"]
        d_str = [f"{pd[k]['mean_waiting_sec']:.2f}" if k in pd else "—" for k in ("d0", "d1", "d2")]
        delta = f"{rec['delta_vs_b0_wait_s']:+.2f}" if rec.get("delta_vs_b0_wait_s") is not None else "—"
        lines.append(
            f"| `{pol}` | {rec['across_draw_mean_wait_s']:.2f} | {rec['between_draw_sd_wait_s']:.2f} "
            f"| {rec['worst_draw_wait_s']:.2f} | {delta} | {rec['collapse_draws']}/{rec['n_draws']} "
            f"| {d_str[0]} | {d_str[1]} | {d_str[2]} |"
        )
    return "\n".join(lines) + "\n"


def summarize_experiment_d_penetration(
    penetration_summaries: Mapping[float, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize nested CV penetration sweep `p_cv ∈ {0.05, 0.10, 0.20, 0.50, 1.00}`."""
    if not penetration_summaries:
        raise ValueError("Experiment D requires at least one penetration summary.")
    by_p_cv: dict[str, Any] = {}
    for p_val in sorted(float(p) for p in penetration_summaries):
        summ = penetration_summaries[p_val]
        if "p_cv" in summ and abs(float(summ["p_cv"]) - p_val) > 1e-6:
            raise ValueError(f"Experiment D penetration mismatch: key {p_val} vs receipt p_cv={summ['p_cv']}")
        if "eval_split" in summ and str(summ["eval_split"]).strip().lower() != "virgin":
            raise ValueError(f"Experiment D requires virgin summaries, got eval_split={summ['eval_split']!r}")
        if not summ.get("rows"):
            raise ValueError(f"Experiment D p_cv={p_val} summary contains zero cell rows.")
        by_p_cv[f"{p_val:.2f}"] = {
            "p_cv": p_val,
            "equal_weight_3city": summ.get("city_tables", {}).get("equal_weight_3city", {}),
            "by_city": summ.get("city_tables", {}).get("by_city", {}),
        }
    return {
        "experiment": "experiment_d_nested_cv_penetration_curve",
        "p_cv_grid": [round(float(p), 4) for p in sorted(penetration_summaries)],
        "by_p_cv": by_p_cv,
    }


def render_experiment_d_report_md(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Experiment D: Nested CV Penetration Curve (`p_cv ∈ {0.05, 0.10, 0.20, 0.50, 1.00}`)",
        "",
        "| `p_cv` | `oracle_mp` | `cons_gp` | `cons_mp` | `cons_sagp` | `cfcmt_lq_b0_mp` | `cfcmt_lq_b0_sagp` | `cfcmt_lq_fs30m_mp` | `cfcmt_lq_fs60m_sagp` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cols = (
        "oracle_mp",
        "cons_gp",
        "cons_mp",
        "cons_sagp",
        "cfcmt_lq_b0_mp",
        "cfcmt_lq_b0_sagp",
        "cfcmt_lq_fs30m_mp",
        "cfcmt_lq_fs60m_sagp",
    )
    for p_key, rec in summary.get("by_p_cv", {}).items():
        eq3 = rec.get("equal_weight_3city", {})
        vals = [f"{eq3[c]['mean_waiting_sec']:.2f}" if c in eq3 else "—" for c in cols]
        lines.append(f"| `{p_key}` | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def render_version_report_md(
    *,
    title: str,
    metadata: Mapping[str, Any],
    city_tables: Mapping[str, Any],
    paired_audits: Mapping[str, Mapping[str, Any]] | None = None,
    pre_registered_families: Mapping[str, Any] | None = None,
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

    if pre_registered_families:
        for fam_key, heading in (
            ("family1_primary_3city", "Pre-Registered Family 1: Primary 3-City Confirmatory (`cfcmt_lq_b0_mp`)"),
            ("family2_frozen_rl_ep16_10seed", "Pre-Registered Family 2: 10-Seed Frozen RL Benchmark (`mplight_cv_ep16`)"),
            ("family3_la_precision", "Pre-Registered Family 3: City-Specific LA Superiority & Non-Inferiority (`margin = +5.0 s`)"),
        ):
            fam = pre_registered_families.get(fam_key)
            comps = fam.get("comparisons", {}) if isinstance(fam, Mapping) else {}
            if not comps:
                continue
            lines.extend(
                [
                    "",
                    f"## {heading}",
                    "",
                    "| Pair | Candidate vs Baseline | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |",
                    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for lbl, entry in comps.items():
                w = entry.get("mean_waiting_sec")
                v = entry.get("system_vehicle_hours")
                seeds_s = ",".join(f"{c}:{n}" for c, n in entry.get("n_paired_seeds", {}).items())
                w_str = f"{w['mean_diff']:+.2f} [{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}]" if w else "—"
                if w and "non_inferior_ci95" in w:
                    w_str += " (NI:PASS)" if w["non_inferior_ci95"] else " (NI:FAIL)"
                wp_str = f"{w['holm_p']:.4g}" if w else "—"
                v_str = f"{v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" if v else "—"
                vp_str = f"{v['holm_p']:.4g}" if v else "—"
                lines.append(
                    f"| `{lbl}` | `{entry['candidate']}` vs `{entry['comparator']}` | `{seeds_s}` "
                    f"| {w_str} | {wp_str} | {v_str} | {vp_str} |"
                )

        for sub_key, heading in (
            ("subcohort_a_legacy_10seed", "Sub-Cohort A: 10-Seed Legacy Benchmark (`...101–...110`)"),
            ("subcohort_b_untouched_replication_10seed", "Sub-Cohort B: 10-Seed Strictly Globally-Untouched Replication (`...111–...120`)"),
        ):
            sub = pre_registered_families.get(sub_key)
            if not isinstance(sub, Mapping):
                continue
            sub_fam = sub.get("family1_primary_3city", {}).get("comparisons", {})
            if not sub_fam:
                continue
            lines.extend(
                [
                    "",
                    f"## {heading}",
                    "",
                    "| Pair | Seeds | Wait Diff (s) [95% CI] | Wait Holm-p | Veh-H Diff [95% CI] | Veh-H Holm-p |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for lbl, entry in sub_fam.items():
                w = entry.get("mean_waiting_sec")
                v = entry.get("system_vehicle_hours")
                seeds_s = ",".join(f"{c}:{n}" for c, n in entry.get("n_paired_seeds", {}).items())
                w_str = f"{w['mean_diff']:+.2f} [{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}]" if w else "—"
                wp_str = f"{w['holm_p']:.4g}" if w else "—"
                v_str = f"{v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" if v else "—"
                vp_str = f"{v['holm_p']:.4g}" if v else "—"
                lines.append(f"| `{lbl}` | `{seeds_s}` | {w_str} | {wp_str} | {v_str} | {vp_str} |")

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

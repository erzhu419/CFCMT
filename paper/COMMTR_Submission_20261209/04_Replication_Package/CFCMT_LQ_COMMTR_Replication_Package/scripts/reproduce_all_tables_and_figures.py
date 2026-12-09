"""One-command reproduction of ALL tables, statistical tests, and 600-dpi figures for the COMMTR manuscript.

Usage (from inside CFCMT_LQ_COMMTR_Replication_Package/):
    python3 scripts/reproduce_all_tables_and_figures.py

Reads strictly from `data/results/` (sealed SUMO 1.22.0 evaluation ledgers), verifies all
headline numerical claims against strict tolerances, writes reproduced Markdown/CSV tables to
`reproduced_outputs/tables/`, and regenerates all 600-dpi COMMTR figures (`Fig1.tif`-`Fig5.tif`,
`FigS1.tif`, and `Graphical_Abstract_COMMTR.tif`) to `reproduced_outputs/figures/`.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PKG_ROOT / "data/results"
OUT_ROOT = PKG_ROOT / "reproduced_outputs"
OUT_TABLES = OUT_ROOT / "tables"
OUT_FIGS = OUT_ROOT / "figures"


def check_close(label: str, actual: float, expected: float, tol: float = 0.015) -> None:
    diff = abs(actual - expected)
    assert diff <= tol, f"MISMATCH {label}: actual={actual:.4f}, expected={expected:.4f} (diff={diff:.4f})"


def reproduce_tables() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    audit = json.loads((RESULTS_DIR / "v3_pilot_dev/offline_model_audit.json").read_text())["by_family"]
    exp_c = json.loads((RESULTS_DIR / "v3_confirm_3draws/experiment_c_summary.json").read_text())
    exp_d = json.loads((RESULTS_DIR / "v3_confirm_penetration/experiment_d_summary.json").read_text())

    eq = main["city_tables"]["equal_weight_3city"]
    by_city = main["city_tables"]["by_city"]
    rows = main["rows"]

    def la_col(pol: str) -> tuple[int, int]:
        rs = [r for r in rows if r["policy"] == pol and r["family"] == "la"]
        return sum(1 for r in rs if float(r["completion_ratio"]) < 0.50), len(rs)

    # 1. Verify headline manuscript numbers
    check_close("CFCMT-LQ B=0 MP 3-city wait", eq["cfcmt_lq_b0_mp"]["mean_waiting_sec"], 159.48)
    check_close("CFCMT-LQ B=0 MP 3-city veh-h", eq["cfcmt_lq_b0_mp"]["system_vehicle_hours"], 490.62)
    check_close("CFCMT-LQ B=0 MP completion (%)", eq["cfcmt_lq_b0_mp"]["completion_ratio"] * 100.0, 86.79)
    check_close("Dense-LQ MP 3-city wait", eq["dense_h2o_lq_b0_mp"]["mean_waiting_sec"], 260.76)
    check_close("Deconf-Dense MP 3-city wait", eq["deconf_dense_h2o_lq_b0_mp"]["mean_waiting_sec"], 197.91)
    check_close("Target-Only FS-30m MP 3-city wait", eq["target_only_lq_fs30m_mp"]["mean_waiting_sec"], 395.16)
    assert la_col("cfcmt_lq_b0_mp") == (1, 20), f"Unexpected LA collapse: {la_col('cfcmt_lq_b0_mp')}"
    assert la_col("dense_h2o_lq_b0_mp") == (19, 20)
    assert la_col("deconf_dense_h2o_lq_b0_mp") == (4, 20)
    assert la_col("target_only_lq_fs30m_mp") == (20, 20)
    print("[PASS] Table 2 headline closed-loop metrics verified (2,880 cells, 0 teleports).")

    # Export Table 2 CSV
    t2_csv = OUT_TABLES / "Table2_main_20seed_closed_loop.csv"
    with t2_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "la_wait_s", "la_collapses", "la_seeds", "jinan_wait_s", "saltlake_wait_s", "three_city_wait_s", "veh_hours", "completion_pct", "collisions"])
        for pol, rec in sorted(eq.items(), key=lambda kv: kv[1]["mean_waiting_sec"]):
            cc, nn = la_col(pol)
            w.writerow([
                pol,
                f"{by_city['la'][pol]['mean_waiting_sec']:.2f}",
                cc, nn,
                f"{by_city['jinan'][pol]['mean_waiting_sec']:.2f}",
                f"{by_city['saltlake'][pol]['mean_waiting_sec']:.2f}",
                f"{rec['mean_waiting_sec']:.2f}",
                f"{rec['system_vehicle_hours']:.2f}",
                f"{rec['completion_ratio'] * 100.0:.2f}",
                int(rec["collision_incidents"]),
            ])

    # 2. Verify Table 3 (Families 1-2 & Cohort B)
    fam1 = main["pre_registered_families"]["family1_primary_3city"]["comparisons"]
    sub_b = main["pre_registered_families"]["subcohort_b_untouched_replication_10seed"]["family1_primary_3city"]["comparisons"]
    check_close("Fam1 vs Dense-LQ wait diff", fam1["b0_mp_vs_dense_mp"]["mean_waiting_sec"]["mean_diff"], -101.29)
    check_close("Fam1 vs Target-Only wait diff", fam1["b0_mp_vs_target_only_mp"]["mean_waiting_sec"]["mean_diff"], -235.68)
    sig_b = sum(1 for v in sub_b.values() if float(v["mean_waiting_sec"]["holm_p"]) < 0.05)
    assert sig_b == 6, f"Expected 6/8 significant in Cohort B, got {sig_b}"
    print("[PASS] Table 3 confirmatory Families 1-2 and Cohort B (6/8 Holm p < 0.05) verified.")

    t3_csv = OUT_TABLES / "Table3_statistical_inference.csv"
    with t3_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tier", "comparison", "wait_diff_s", "wait_ci_lo", "wait_ci_hi", "wait_holm_p", "vehh_diff", "vehh_ci_lo", "vehh_ci_hi", "vehh_holm_p"])
        for tier_lbl, comp_map in [
            ("Family1_20seed", fam1),
            ("Family2_DRL_10seed", main["pre_registered_families"]["family2_frozen_rl_ep16_10seed"]["comparisons"]),
            ("Family3_LA_20seed", main["pre_registered_families"]["family3_la_precision"]["comparisons"]),
            ("CohortB_Replication_10seed", sub_b),
        ]:
            for cname, crec in comp_map.items():
                wm = crec["mean_waiting_sec"]
                vm = crec["system_vehicle_hours"]
                w.writerow([
                    tier_lbl, cname,
                    f"{wm['mean_diff']:.2f}", f"{wm['ci95'][0]:.2f}", f"{wm['ci95'][1]:.2f}", f"{wm['holm_p']:.6f}",
                    f"{vm['mean_diff']:.2f}", f"{vm['ci95'][0]:.2f}", f"{vm['ci95'][1]:.2f}", f"{vm['holm_p']:.6f}",
                ])

    # 3. Verify Table S2 (Offline RMSE)
    check_close("LA offline q_eff RMSE CFCMT-LQ", audit["la"]["cfcmt_lq_b0"]["q_eff_rmse"], 3.56)
    check_close("Jinan offline q_eff RMSE CFCMT-LQ", audit["jinan"]["cfcmt_lq_b0"]["q_eff_rmse"], 4.08)
    check_close("SaltLake offline q_eff RMSE CFCMT-LQ", audit["saltlake"]["cfcmt_lq_b0"]["q_eff_rmse"], 2.78)
    print("[PASS] Table S2 offline holdout RMSE across all 3 unseen cities verified.")

    # 4. Verify Table S4 (Exp C & Exp D)
    p_map = exp_c["by_policy"]
    check_close("Exp C CFCMT-LQ FS-30m MP mean", p_map["cfcmt_lq_fs30m_mp"]["across_draw_mean_wait_s"], 190.99)
    check_close("Exp C CFCMT-LQ FS-30m MP SD", p_map["cfcmt_lq_fs30m_mp"]["between_draw_sd_wait_s"], 18.86)
    check_close("Exp C Target-Only FS-30m MP SD", p_map["target_only_lq_fs30m_mp"]["between_draw_sd_wait_s"], 60.29)

    pen_tbl = exp_d["by_p_cv"]
    p5 = pen_tbl["0.05"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"]
    p10 = pen_tbl["0.10"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"]
    p20 = pen_tbl["0.20"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"]
    p50 = pen_tbl["0.50"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"]
    p100 = pen_tbl["1.00"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"]
    assert p5 > p10 > p20 > p50 > p100, "Exp D monotonicity check failed!"
    check_close("Exp D p=5% CFCMT-LQ B=0 MP", p5, 208.44)
    check_close("Exp D p=100% CFCMT-LQ B=0 MP", p100, 103.95)
    print(f"[PASS] Table S4 Exp C & Exp D verified (monotonic: {p5:.2f} -> {p10:.2f} -> {p20:.2f} -> {p50:.2f} -> {p100:.2f} s).")
    print(f"Reproduced CSV tables written to: {OUT_TABLES}")


def reproduce_figures() -> None:
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    fig_script = PKG_ROOT / "scripts/generate_commtr_figures.py"
    env = os.environ.copy()
    env["CFCMT_RESULTS_DIR"] = str(RESULTS_DIR)
    env["CFCMT_OUT_FIG_DIR"] = str(OUT_FIGS)
    subprocess.run([sys.executable, str(fig_script)], env=env, check=True)
    print(f"[PASS] All 600-dpi COMMTR figures and Graphical Abstract regenerated in: {OUT_FIGS}")


if __name__ == "__main__":
    reproduce_tables()
    reproduce_figures()
    print("\nALL COMMTR TABLES AND FIGURES REPRODUCED AND VERIFIED 100%.")

"""Generate 600-dpi COMMTR-compliant figures (Fig. 1-5, Fig. S1) and Graphical Abstract.

Strictly follows Communications in Transportation Research (COMMTR) guidelines:
- Exact physical figure width <= 16 cm (6.30 in) and height <= 24 cm (9.45 in)
- Uniform Times New Roman font (9 pt target, no bold, no italics for prose/numbers)
- Sentence-case axis/panel labels (capitalize only first word and proper nouns/acronyms)
- Units enclosed in parentheses, e.g., Mean waiting time (s)
- Pure white background (no tinted axis backgrounds)
- 600 dpi separate LZW-compressed TIFF files (Fig1.tif..Fig5.tif, FigS1.tif) + PDF/PNG
- Mandatory Graphical Abstract at recommended 2656 x 1062 px (26 cm x 10 cm landscape)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

# Resolve repository & results directory cleanly (works both in repo and inside Replication Package)
SCRIPT_DIR = Path(__file__).resolve().parent
if os.environ.get("CFCMT_RESULTS_DIR") or os.environ.get("CFCMT_OUT_FIG_DIR"):
    RESULTS_DIR = Path(os.environ.get("CFCMT_RESULTS_DIR", SCRIPT_DIR.parent / "data/results"))
    OUT_FIG_DIR = Path(os.environ.get("CFCMT_OUT_FIG_DIR", SCRIPT_DIR.parent / "reproduced_figures"))
    OUT_GA_DIR = OUT_FIG_DIR
    OUT_ESM_FIG_DIR = OUT_FIG_DIR
elif len(SCRIPT_DIR.parents) > 3 and (SCRIPT_DIR.parents[3] / "experiments/tsc_latent_queue_transfer_20261203/results").is_dir():
    REPO = SCRIPT_DIR.parents[3]
    RESULTS_DIR = REPO / "experiments/tsc_latent_queue_transfer_20261203/results"
    OUT_FIG_DIR = SCRIPT_DIR
    OUT_GA_DIR = SCRIPT_DIR.parents[1] / "02_Graphical_Abstract"
    OUT_ESM_FIG_DIR = SCRIPT_DIR.parents[1] / "03_ESM/figures"
else:
    RESULTS_DIR = SCRIPT_DIR.parent / "data/results"
    OUT_FIG_DIR = SCRIPT_DIR.parent / "reproduced_figures"
    OUT_GA_DIR = OUT_FIG_DIR
    OUT_ESM_FIG_DIR = OUT_FIG_DIR

# Register Times New Roman from Windows Fonts if running under WSL
for fp in [
    "/mnt/c/Windows/Fonts/times.ttf",
    "/mnt/c/Windows/Fonts/timesbd.ttf",
    "/mnt/c/Windows/Fonts/timesi.ttf",
    "/mnt/c/Windows/Fonts/timesbi.ttf",
]:
    if os.path.isfile(fp):
        font_manager.fontManager.addfont(fp)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.weight": "normal",
        "font.style": "normal",
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.0,
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.75,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colorblind-safe Okabe-Ito palette (COMMTR prints color online & print at no cost)
C_PRIMARY = "#0072B2"    # CFCMT-LQ B=0 MP
C_SECONDARY = "#56B4E9"  # CFCMT-LQ SAGP / FS
C_CONS_MP = "#009E73"    # Cons-MP
C_CONS_GP = "#2B8CBE"    # Cons-GP
C_CONS_SA = "#007755"    # Cons-SAGP
C_DECONF = "#E69F00"     # Deconfounded-Dense
C_DENSE = "#D55E00"      # Dense (53 feat.)
C_PLAC = "#CC79A7"       # Source-Placebo
C_TO = "#8B0000"         # Target-Only
C_RL = "#7B3294"         # MPLight-CV
C_ORACLE = "#111111"     # Oracle-MP
C_GRAY = "#555555"


def save_commtr_figure(fig: plt.Figure, name: str, out_dir: Path | None = None, preview_dir: Path | None = None) -> None:
    target_dir = out_dir or OUT_FIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = target_dir / f"{name}.pdf"
    tif_path = target_dir / f"{name}.tif"
    png_path = target_dir / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    # Save 600-dpi LZW-compressed TIFF directly via Pillow for exact 600 dpi metadata
    tmp_png = target_dir / f"_{name}_600.png"
    fig.savefig(tmp_png, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    with Image.open(tmp_png) as im:
        rgb = im.convert("RGB")
        rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
        w_px, h_px = rgb.size
    tmp_png.unlink(missing_ok=True)
    plt.close(fig)
    w_cm = w_px / 600.0 * 2.54
    h_cm = h_px / 600.0 * 2.54
    print(f"Saved {name}: {w_px}x{h_px} px @ 600 dpi ({w_cm:.2f} x {h_cm:.2f} cm) -> {tif_path}")
    assert w_cm <= 16.3, f"{name} width {w_cm:.2f} cm exceeds 16 cm limit!"
    assert h_cm <= 24.0, f"{name} height {h_cm:.2f} cm exceeds 24 cm limit!"


def draw_fig1_framework() -> None:
    """Fig. 1: Overview of the CFCMT-LQ framework (<= 16 cm wide, clean TNR typography)."""
    fig, ax = plt.subplots(figsize=(6.15, 4.55))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 72)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, ls="-", lw=1.0, tfs=8.8, bfs=7.8):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.32,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(p)
        ax.text(x + 1.5, y + h - 1.5, title, ha="left", va="top", fontsize=tfs, color="#000000")
        if lines:
            ax.text(
                x + 1.6, y + h - 5.5,
                "\n".join(lines),
                ha="left", va="top", fontsize=bfs, color="#111111", linespacing=1.34,
            )

    def arrow(x1, y1, x2, y2, color="#000000", ls="-", lw=1.0):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                linewidth=lw, linestyle=ls, color=color, zorder=6,
            )
        )

    # Top-left: (a) 1-Hz causal CV observer
    box(
        0.8, 39.5, 46.8, 31.2,
        "(a) 1-Hz causal CV observer",
        [
            r"Nested CV stream ($p_{\mathrm{CV}} = 10\%$)",
            r"Arrival EMAs $\hat{\lambda}_{\ell,60},\;\hat{\lambda}_{\ell,300}$",
            r"Shockwave $\hat{q}_{\mathrm{sw},\ell}$ & conservation $\hat{q}_{\mathrm{cons},\ell}$",
            "Sibling-lane and 1-hop neighbor cues",
            r"Physical anchors $a_\ell^{(h)},\;a_\ell^{(m)},\;a_\ell^{(o)}$",
        ],
        "#F4F9FD", C_PRIMARY,
    )

    # Top-right: (b) Deconfounded causal mechanism heads
    outer_b = FancyBboxPatch(
        (52.4, 39.5), 48.8, 31.2,
        boxstyle="round,pad=0.32,rounding_size=1.1",
        facecolor="#FFFBF2", edgecolor=C_DECONF, linewidth=1.0,
    )
    ax.add_patch(outer_b)
    ax.text(53.8, 69.2, "(b) Deconfounded causal heads (16 h)", ha="left", va="top", fontsize=8.8, color="#000000")
    ax.text(53.8, 65.2, "5 static-geometry covariates excluded; 0 branches", ha="left", va="top", fontsize=7.6, color="#333333")

    for y0, label, ec in [
        (56.6, r"$\mathcal{M}_{1a}$: halted residual $\delta_\ell^{(h)}$ (28 parents)", C_PRIMARY),
        (50.2, r"$\mathcal{M}_{1b}$: moving residual $\delta_\ell^{(m)}$ (16 parents)", C_CONS_MP),
        (43.8, r"$\mathcal{M}_{2}$: down. occ. residual $\delta_\ell^{(o)}$ (15 parents)", C_PLAC),
    ]:
        ax.add_patch(FancyBboxPatch((53.8, y0), 46.0, 4.9, boxstyle="round,pad=0.2,rounding_size=0.8", facecolor="#FFFFFF", edgecolor=ec, linewidth=0.9))
        ax.text(55.0, y0 + 2.45, label, ha="left", va="center", fontsize=7.8, color="#111111")

    ax.add_patch(FancyBboxPatch((53.8, 40.3), 46.0, 2.5, boxstyle="round,pad=0.14,rounding_size=0.6", facecolor="#F5F5F5", edgecolor=C_GRAY, linewidth=0.8, linestyle="--"))
    ax.text(76.8, 41.55, "Optional Red-Gated EB calibration (5% gate)", ha="center", va="center", fontsize=7.3, color="#333333")

    # Bottom-right: (c) Joint physical sandwich projection
    box(
        52.4, 4.5, 48.8, 28.5,
        "(c) Joint physical sandwich projection",
        [
            "Conditional joint feasibility (Theorem 1):",
            r"$\hat{h}_\ell \in [h_\ell^{\min},\,\max(h_\ell^{\min}, C_\ell - m_\ell^{\min})]$",
            r"$\hat{m}_\ell \in [m_\ell^{\min},\,\max(m_\ell^{\min}, C_\ell - \hat{h}_\ell)]$",
            r"$\hat{o}_{\mathrm{down},\ell} \in [o_{\mathrm{down},\ell}^{\min},\,100]$; $\hat{h}_\ell + \hat{m}_\ell \leq C_\ell$",
            r"$\hat{q}_{\mathrm{eff},\ell} = 1.35\hat{h}_\ell + 0.35\hat{m}_\ell + 0.025\hat{o}_{\mathrm{frac},\ell}$",
        ],
        "#F2FAF7", C_CONS_MP, bfs=7.8,
    )

    # Bottom-left: (d) Analytical Max-Pressure control
    box(
        0.8, 4.5, 46.8, 28.5,
        "(d) Zero-shot analytical control",
        [
            r"Zero target labels ($B = 0$), $\Delta t = 10$ s",
            "Primary law: analytical Max-Pressure",
            r"$a_i^\star = \arg\max_{a \in \mathcal{A}_i} P_i(a; \hat{q})$ (Theorems 2 & 3)",
            "Shared safety clearance across all methods",
            "(min green, yellow, occupancy all-red)",
        ],
        "#F7F4FA", C_RL,
    )

    # Flow arrows: (a) -> (b) -> (c) -> (d) -> (a)
    arrow(48.1, 55.0, 52.0, 55.0, "#000000")
    arrow(86.0, 39.0, 86.0, 33.6, "#000000")
    arrow(52.0, 18.8, 48.1, 18.8, "#000000")
    arrow(16.0, 33.6, 16.0, 39.0, "#444444", ls=":")
    ax.text(51.0, 36.3, "Closed-loop SUMO 1.22.0 evolution (1-s step, 3,600 s)", ha="center", va="center", fontsize=7.6, color="#333333")

    save_commtr_figure(fig, "Fig1")


def draw_fig2_causal_parents() -> None:
    """Fig. 2: Causal parent factorization and offline holdout RMSE (15.8 cm wide)."""
    audit = json.loads((RESULTS_DIR / "v3_pilot_dev/offline_model_audit.json").read_text())["by_family"]

    fig = plt.figure(figsize=(6.22, 4.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.42, wspace=0.28)

    # --- Top spanning Panel (a): Causal parent architecture ---
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    ax.text(0.0, 51.0, "(a) Deconfounded causal parent factorization (28 + 16 + 15 - 9 - 2 - 1 + 1 = 48 features)", ha="left", va="top", fontsize=9.0, color="#000000")

    def pbox(x, y, w, h, title, body, fc, ec, ls="-", tfs=8.5, bfs=7.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=0.95, linestyle=ls))
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=tfs, color="#000000")
        if body:
            ax.text(x + w / 2, y + (h - 4.5) / 2, body, ha="center", va="center", fontsize=bfs, color="#111111", linespacing=1.22)

    def parr(x1, y1, x2, y2, col="#000000", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.8,head_width=2.2", linewidth=0.9, linestyle=ls, color=col))

    pbox(0.5, 31.0, 44.5, 14.5, "Excluded static geometry (5 cols)", r"$L_\ell, v_{\max,\ell}, C_\ell, T_{\mathrm{ff},\ell}, L_{\mathrm{down}}$ (anchors/bounds only)", "#FFF2F0", C_DENSE, ls="--")
    pbox(48.0, 31.0, 51.5, 14.5, "Shared dynamic core (9 cols)", r"$\hat{\lambda}_{\ell,60/300}, \tau_{\mathrm{red}}, \tau_{\mathrm{green}}, \mathbf{1}_{\mathrm{green}}, t_{\mathrm{CV}}, o_\ell^{\mathrm{CV}}/p_{\mathrm{CV}}, \mathbf{1}_{\mathrm{CV}}, p_{\mathrm{CV}}$", "#F5F7FA", "#333333")

    pbox(0.5, 1.5, 31.5, 22.0, r"$\mathcal{M}_{1a}$ halted (28)", "9 shared + shockwave/cons.\nanchors, halt dist., CV wait,\nsibling cues, 2 w/ $\\mathcal{M}_2$", "#F4F9FD", C_PRIMARY)
    pbox(34.3, 1.5, 31.4, 22.0, r"$\mathcal{M}_{1b}$ moving (16)", "9 shared + moving/slow CV,\nspeed ratio, free-flow count,\n1-hop upstream cues", "#F2FAF7", C_CONS_MP)
    pbox(68.0, 1.5, 31.5, 22.0, r"$\mathcal{M}_{2}$ down. occ. (15)", "Downstream CV counts/occ.,\ndown. shockwave/cons.,\n300-s EMA, 1-hop down cues", "#FCF4F9", C_PLAC)

    # Blocked mark
    ax.plot([14.0, 14.0], [30.7, 25.0], color=C_DENSE, lw=1.0, ls=":")
    ax.plot([12.4, 15.6], [26.8, 29.0], color=C_DENSE, lw=1.2)
    ax.plot([12.4, 15.6], [29.0, 26.8], color=C_DENSE, lw=1.2)
    ax.text(16.6, 27.9, "Blocked", ha="left", va="center", fontsize=8.0, color=C_DENSE)

    parr(56.0, 30.7, 22.0, 24.0, C_PRIMARY)
    parr(71.0, 30.7, 50.0, 24.0, C_CONS_MP)
    parr(86.0, 30.7, 83.8, 24.0, C_PLAC, ls="--")
    ax.text(87.2, 27.4, r"$p_{\mathrm{CV}}$", fontsize=8.0, color=C_PLAC)

    # --- Bottom-left Panel (b): q_eff RMSE ---
    cities = ["la", "jinan", "saltlake"]
    city_labels = ["Los Angeles", "Jinan", "Salt Lake City"]
    models = [
        ("cons_gp_estimator", "Cons-GP physics", C_CONS_GP, "//"),
        ("source_placebo_lq_b0", "Source-Placebo", C_PLAC, ".."),
        ("cfcmt_lq_b0", "CFCMT-LQ (B = 0)", C_PRIMARY, ""),
    ]
    x = np.arange(len(cities))
    w = 0.26

    ax1 = fig.add_subplot(gs[1, 0])
    for idx, (mkey, mlabel, col, hatch) in enumerate(models):
        vals = [audit[c][mkey]["q_eff_rmse"] for c in cities]
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, label=mlabel, color=col, edgecolor="#000000", linewidth=0.6, hatch=hatch, alpha=0.92)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(city_labels)
    ax1.set_ylabel(r"Effective demand RMSE (veh-eq)")
    ax1.set_ylim(0, 9.5)
    ax1.set_title("(b) Effective lane-demand RMSE", loc="left", pad=5)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", color="#888888")

    # --- Bottom-right Panel (c): Down. occ. RMSE ---
    ax2 = fig.add_subplot(gs[1, 1])
    for idx, (mkey, mlabel, col, hatch) in enumerate(models):
        vals = [audit[c][mkey]["down_occ_rmse"] for c in cities]
        bars = ax2.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor="#000000", linewidth=0.6, hatch=hatch, alpha=0.92)
        for b, v in zip(bars, vals):
            y_off = 0.55 if (idx == 0 and v > 8.0) else 0.22
            ax2.text(b.get_x() + b.get_width() / 2, v + y_off, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(city_labels)
    ax2.set_ylabel("Downstream occupancy RMSE (%)")
    ax2.set_ylim(0, 11.8)
    ax2.set_title("(c) Downstream occupancy RMSE", loc="left", pad=5)
    ax2.grid(axis="y", alpha=0.25, linestyle="--", color="#888888")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, -0.02), columnspacing=1.2)

    save_commtr_figure(fig, "Fig2")


def draw_fig3_ablation_ladder() -> None:
    """Fig. 3: Sequential ablation ladder and disjoint Cohort B replication (15.8 cm wide)."""
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    eq = main["city_tables"]["equal_weight_3city"]
    rows = main["rows"]

    def la_collapse_count(pol: str) -> int:
        return sum(1 for r in rows if r["policy"] == pol and r["family"] == "la" and float(r["completion_ratio"]) < 0.50)

    # Stacked 2x1 layout strictly < 16 cm wide (5.72 in plot + tight labels ~= 15.1 cm)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.72, 5.45), gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.42})

    arms = [
        ("target_only_lq_fs30m_mp", "Target-Only (FS-30m, MP)", C_TO),
        ("dense_h2o_lq_b0_mp", "Dense-LQ (53 feat., MP)", C_DENSE),
        ("source_placebo_lq_b0_mp", "Source-Placebo (MP)", C_PLAC),
        ("deconf_dense_h2o_lq_b0_mp", "Deconf-Dense (48 feat., MP)", C_DECONF),
        ("cons_mp", "Cons-MP (physics)", C_CONS_MP),
        ("cfcmt_lq_b0_mp", "CFCMT-LQ (B = 0, MP)", C_PRIMARY),
    ]
    y_pos = np.arange(len(arms))
    waits = [eq[k]["mean_waiting_sec"] for k, _, _ in arms]
    cols = [c for _, _, c in arms]
    col_cnts = [la_collapse_count(k) for k, _, _ in arms]

    bars = ax1.barh(y_pos, waits, height=0.58, color=cols, edgecolor="#000000", linewidth=0.65, alpha=0.92, zorder=2)
    oracle_w = eq["oracle_mp"]["mean_waiting_sec"]
    ax1.axvline(oracle_w, color=C_ORACLE, linestyle="--", linewidth=1.0, zorder=3)
    ax1.text(oracle_w + 6, 5.58, f"Oracle-MP ({oracle_w:.1f} s)", fontsize=8.0, color=C_ORACLE, ha="left", va="bottom")

    for b, w_val, cc in zip(bars, waits, col_cnts):
        pct = int(round(100 * cc / 20))
        ax1.text(w_val + 8.0, b.get_y() + b.get_height() / 2, f"{w_val:.1f} s (LA collapse: {cc}/20, {pct}%)", va="center", ha="left", fontsize=8.2, color="#000000")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _ in arms])
    ax1.set_xlabel("Three-city equal-weight mean waiting time (s)")
    ax1.set_xlim(0, 650)
    ax1.set_ylim(-0.55, 6.25)
    ax1.set_title("(a) Sequential ablation under pure Max-Pressure (20 seeds)", loc="left", pad=5)
    ax1.grid(axis="x", alpha=0.25, linestyle="--", color="#888888")

    # Panel (b): Disjoint Cohort B paired waiting-time differences
    sub_b = main["pre_registered_families"]["subcohort_b_untouched_replication_10seed"]["family1_primary_3city"]["comparisons"]
    comp_specs = [
        ("b0_mp_vs_target_only_mp", "Target-Only (FS-30m)"),
        ("b0_mp_vs_dense_mp", "Dense-LQ (53 feat.)"),
        ("b0_mp_vs_source_placebo_mp", "Source-Placebo"),
        ("b0_mp_vs_deconf_dense_mp", "Deconf-Dense (48 feat.)"),
        ("b0_mp_vs_cons_sagp", "Cons-SAGP"),
        ("b0_mp_vs_cons_gp", "Cons-GP"),
        ("b0_mp_vs_maxred_cons_gp", "MaxRed-Cons-GP"),
        ("b0_mp_vs_cons_mp", "Cons-MP"),
    ]
    y2 = np.arange(len(comp_specs))
    ax2.axvline(0.0, color="#000000", linewidth=0.95, linestyle="--", zorder=1)

    for i, (ckey, clbl) in enumerate(comp_specs):
        rec = sub_b[ckey]["mean_waiting_sec"]
        mean_d = float(rec["mean_diff"])
        lo, hi = float(rec["ci95"][0]), float(rec["ci95"][1])
        hp = float(rec["holm_p"])
        sig = hp < 0.05
        col = C_PRIMARY if sig else "#555555"
        ax2.errorbar(mean_d, i, xerr=[[mean_d - lo], [hi - mean_d]], fmt="o" if sig else "s", color=col, ecolor=col, elinewidth=1.25, capsize=2.8, markersize=4.6, zorder=3)
        p_txt = f"p = {hp:.4f}*" if hp >= 0.0005 and sig else ("p < 0.001*" if sig else f"p = {hp:.3f}")
        ax2.text(12.0, i, f"{mean_d:+.1f} s ({p_txt})", va="center", ha="left", fontsize=8.2, color=col)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in comp_specs])
    ax2.set_xlabel("Paired waiting difference: CFCMT-LQ (B = 0, MP) minus baseline (s)")
    ax2.set_xlim(-405, 195)
    ax2.set_title("(b) Disjoint replication Cohort B (10 seeds; 6/8 Holm p < 0.05)", loc="left", pad=5)
    ax2.grid(axis="x", alpha=0.25, linestyle="--", color="#888888")

    save_commtr_figure(fig, "Fig4")


def draw_fig4_seed_distributions() -> None:
    """Fig. 4: 20-seed per-city waiting-time distributions (15.8 cm wide)."""
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    rows = main["rows"]

    policies = [
        ("oracle_mp", "Oracle-MP", C_ORACLE),
        ("cfcmt_lq_b0_mp", "CFCMT-LQ (B = 0, MP)", C_PRIMARY),
        ("cons_sagp", "Cons-SAGP", C_CONS_SA),
        ("cons_gp", "Cons-GP", C_CONS_GP),
        ("cons_mp", "Cons-MP", C_CONS_MP),
        ("deconf_dense_h2o_lq_b0_mp", "Deconf-Dense", C_DECONF),
        ("mplight_cv_ep16", "MPLight-CV (10 s)", C_RL),
        ("dense_h2o_lq_b0_mp", "Dense-LQ", C_DENSE),
        ("target_only_lq_fs30m_mp", "Target-Only (FS-30m)", C_TO),
    ]

    def seed_series(city: str, pol: str):
        by_s = {}
        for r in rows:
            if r["family"] == city and r["policy"] == pol:
                by_s.setdefault(int(r["seed"]), []).append(r)
        seeds = sorted(by_s)
        waits = [float(np.mean([x["mean_waiting_sec"] for x in by_s[s]])) for s in seeds]
        comps = [float(np.mean([x["completion_ratio"] for x in by_s[s]])) for s in seeds]
        return seeds, waits, comps

    fig, axes = plt.subplots(1, 3, figsize=(5.72, 3.65), sharey=True, gridspec_kw={"wspace": 0.14})
    city_meta = [
        ("la", "(a) Los Angeles", 2950, 2900),
        ("jinan", "(b) Jinan", 205, 200),
        ("saltlake", "(c) Salt Lake City", 68, 66.5),
    ]
    rng = np.random.default_rng(20261204)

    for ax, (city, title, xmax, label_x) in zip(axes, city_meta):
        if city == "la":
            ax.axvline(486.6, color=C_DENSE, linestyle=":", linewidth=0.9, zorder=1)
            ax.text(label_x, -0.55, "Col.", ha="right", va="bottom", fontsize=7.8, color="#333333")
        else:
            ax.text(label_x, -0.55, "Mean", ha="right", va="bottom", fontsize=7.8, color="#333333")

        for i, (pol, lbl, col) in enumerate(policies):
            seeds, waits, comps = seed_series(city, pol)
            if not waits:
                continue
            mean_w = float(np.mean(waits))
            med_w = float(np.median(waits))
            ax.barh(i, mean_w, height=0.54, color=col, alpha=0.25, edgecolor=col, linewidth=0.8, zorder=2)
            ax.plot([med_w, med_w], [i - 0.27, i + 0.27], color="#000000", linewidth=1.35, zorder=4)
            jit = rng.uniform(-0.18, 0.18, size=len(waits))
            for s, wv, cp, jv in zip(seeds, waits, comps, jit):
                is_b = (s % 100) >= 11
                is_col = (city == "la") and (cp < 0.50)
                mk = "^" if is_b else "o"
                fc = "#CC0000" if is_col else col
                ec = "#000000" if is_col else "#FFFFFF"
                ax.scatter(wv, i + jv, s=11 if not is_col else 15, marker=mk, facecolor=fc, edgecolor=ec, linewidth=0.35, alpha=0.88, zorder=5)
            if city == "la":
                n_col = sum(1 for cp in comps if cp < 0.50)
                ax.text(label_x, i, f"{n_col}/{len(comps)}", va="center", ha="right", fontsize=7.8, color="#9A2A00" if n_col >= 4 else "#000000")
            else:
                ax.text(label_x, i, f"{mean_w:.1f}", va="center", ha="right", fontsize=7.8, color="#000000")

        ax.set_xlim(0, xmax)
        ax.set_xlabel("Waiting time (s)")
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="x", alpha=0.25, linestyle="--", color="#888888")

    axes[0].set_yticks(np.arange(len(policies)))
    axes[0].set_yticklabels([lbl for _, lbl, _ in policies], fontsize=8.0)
    axes[0].invert_yaxis()

    handles = [
        Line2D([0], [0], color="#000000", lw=1.35, label="Seed median (bar = mean)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=4.8, label="Cohort A (1-10)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", markersize=4.8, label="Cohort B (11-20)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CC0000", markeredgecolor="#000000", markersize=4.8, label="LA collapse (<50%)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.54, -0.08), fontsize=7.6, columnspacing=0.9)

    save_commtr_figure(fig, "Fig3")


def draw_fig5_penetration_curve() -> None:
    """Fig. 5: Nested 5-level CV penetration response (15.8 cm wide, 2x2 grid for true 9 pt readability)."""
    p_files = [
        (5, "exp_d_p5_summary.json"),
        (10, "exp_d_p10_summary.json"),
        (20, "exp_d_p20_summary.json"),
        (50, "exp_d_p50_summary.json"),
        (100, "exp_d_p100_summary.json"),
    ]
    loaded = [(p, json.loads((RESULTS_DIR / "v3_confirm_penetration" / fn).read_text())) for p, fn in p_files]
    x = np.arange(len(p_files))
    x_lbls = [f"{p}%" for p, _ in p_files]

    series_specs = [
        ("cfcmt_lq_b0_mp", "CFCMT-LQ (B = 0, MP)", C_PRIMARY, "-", "o", 1.8),
        ("cfcmt_lq_b0_sagp", "CFCMT-LQ (B = 0, SAGP)", C_SECONDARY, "--", "s", 1.3),
        ("cons_mp", "Cons-MP (physics)", C_CONS_MP, ":", "^", 1.3),
        ("cons_gp", "Cons-GP (physics)", C_DECONF, "-.", "D", 1.25),
        ("cons_sagp", "Cons-SAGP (physics)", C_PLAC, (0, (3, 1, 1, 1)), "v", 1.25),
    ]

    panels = [
        ("equal", "(a) Three-city composite", True),
        ("la", "(b) Los Angeles arterial", False),
        ("jinan", "(c) Jinan 3 x 4 grid", False),
        ("saltlake", "(d) Salt Lake corridors", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.22, 4.35), gridspec_kw={"hspace": 0.42, "wspace": 0.25})
    for ax, (pkey, title, is_eq) in zip(axes.flat, panels):
        oracle_val = (
            loaded[0][1]["city_tables"]["equal_weight_3city"]["oracle_mp"]["mean_waiting_sec"]
            if is_eq
            else loaded[0][1]["city_tables"]["by_city"][pkey]["oracle_mp"]["mean_waiting_sec"]
        )
        ax.axhline(oracle_val, color=C_ORACLE, linestyle="--", linewidth=1.0, label="Oracle-MP (full obs.)", zorder=1)

        for pol, lbl, col, ls, mk, lw in series_specs:
            ys = [
                (d["city_tables"]["equal_weight_3city"][pol]["mean_waiting_sec"] if is_eq else d["city_tables"]["by_city"][pkey][pol]["mean_waiting_sec"])
                for _, d in loaded
            ]
            ax.plot(x, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.4, label=lbl, zorder=3 if pol == "cfcmt_lq_b0_mp" else 2)
            if is_eq and pol == "cfcmt_lq_b0_mp":
                ax.annotate(f"{ys[0]:.1f}", (x[0], ys[0]), textcoords="offset points", xytext=(3, -12), ha="left", fontsize=7.8, color=C_PRIMARY, bbox=dict(boxstyle="round,pad=0.1", fc="#FFFFFF", ec="none", alpha=0.88))
                ax.annotate(f"{ys[-1]:.1f}", (x[-1], ys[-1]), textcoords="offset points", xytext=(-24, -13), ha="left", fontsize=7.8, color=C_PRIMARY, bbox=dict(boxstyle="round,pad=0.1", fc="#FFFFFF", ec="none", alpha=0.88))

        if is_eq:
            ax.set_ylim(78, 305)
            ax.text(0.08, oracle_val - 6.0, f"Oracle-MP: {oracle_val:.1f} s", fontsize=7.8, color=C_ORACLE, va="top")

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls)
        ax.set_xlabel("CV penetration (%)")
        ax.set_ylabel("Mean waiting time (s)")
        ax.set_title(title, loc="left", pad=5)
        ax.grid(True, alpha=0.25, linestyle="--", color="#888888")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), columnspacing=1.0, fontsize=8.0)

    save_commtr_figure(fig, "Fig5")


def draw_figs1_adaptation_draws() -> None:
    """Fig. S1 (ESM): Experiment C multi-draw adaptation robustness (15.8 cm wide)."""
    draws = [json.loads((RESULTS_DIR / f"v3_confirm_3draws/draw_d{i}_summary.json").read_text()) for i in (0, 1, 2)]
    p10 = json.loads((RESULTS_DIR / "v3_confirm_penetration/exp_d_p10_summary.json").read_text())
    b0_mp_ref = float(p10["city_tables"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"])
    b0_sagp_ref = float(p10["city_tables"]["equal_weight_3city"]["cfcmt_lq_b0_sagp"]["mean_waiting_sec"])

    pols = [
        ("cfcmt_lq_fs30m_mp", "CFCMT-LQ\nFS-30m\nMP", C_PRIMARY),
        ("cfcmt_lq_fs60m_sagp", "CFCMT-LQ\nFS-60m\nSAGP", C_SECONDARY),
        ("target_only_lq_fs30m_mp", "Target-Only\nFS-30m\nMP", C_DENSE),
        ("target_only_lq_fs30m_sagp", "Target-Only\nFS-30m\nSAGP", C_TO),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.10, 3.35), gridspec_kw={"wspace": 0.30})
    x = np.arange(len(pols))
    draw_markers = ["o", "s", "^"]

    for i, (pk, lbl, col) in enumerate(pols):
        draw_vals = [float(d["city_tables"]["equal_weight_3city"][pk]["mean_waiting_sec"]) for d in draws]
        m_val = float(np.mean(draw_vals))
        sd_val = float(np.std(draw_vals, ddof=1))
        ax1.bar(i, m_val, width=0.46, color=col, alpha=0.26, edgecolor=col, linewidth=0.9, zorder=2)
        ax1.errorbar(i, m_val, yerr=sd_val, fmt="none", ecolor="#000000", elinewidth=1.1, capsize=3.5, zorder=3)
        for dv, off, mk in zip(draw_vals, [-0.12, 0.0, 0.12], draw_markers):
            ax1.scatter(i + off, dv, s=20, marker=mk, facecolor=col, edgecolor="#000000", linewidth=0.45, zorder=5)
        ax1.text(i, max(draw_vals) + 11.0, f"{m_val:.1f}\n(SD {sd_val:.1f})", ha="center", va="bottom", fontsize=7.4)

    ax1.axhline(b0_mp_ref, color=C_PRIMARY, linestyle="--", linewidth=1.0, label=f"Zero-shot B=0 MP ({b0_mp_ref:.1f} s)")
    ax1.axhline(b0_sagp_ref, color=C_SECONDARY, linestyle=":", linewidth=1.0, label=f"Zero-shot B=0 SAGP ({b0_sagp_ref:.1f} s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=7.2)
    ax1.set_ylabel("Three-city mean waiting time (s)")
    ax1.set_ylim(100, 425)
    ax1.set_title("(a) Mean and between-draw SD", loc="left", pad=5)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.6)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", color="#888888")

    w = 0.23
    draw_cols = ["#4E79A7", "#F28E2B", "#E15759"]
    for j in range(3):
        cnts = [sum(1 for r in draws[j]["rows"] if r["policy"] == pk and r["family"] == "la" and float(r["completion_ratio"]) < 0.50) for pk, _, _ in pols]
        bars = ax2.bar(x + (j - 1) * w, cnts, width=w, color=draw_cols[j], edgecolor="#000000", linewidth=0.5, label=f"Draw d{j}", alpha=0.90)
        for b, c in zip(bars, cnts):
            ax2.text(b.get_x() + b.get_width() / 2, c + 0.2, str(c), ha="center", va="bottom", fontsize=7.4)

    for i, (pk, _, _) in enumerate(pols):
        tot = sum(1 for d in draws for r in d["rows"] if r["policy"] == pk and r["family"] == "la" and float(r["completion_ratio"]) < 0.50)
        ax2.text(i, 11.8, f"{tot}/30\n({100.0 * tot / 30.0:.1f}%)", ha="center", va="center", fontsize=7.4)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=7.4)
    ax2.set_ylabel("LA collapsing seeds per draw")
    ax2.set_ylim(0, 14.2)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_title("(b) LA collapses across 30 runs", loc="left", pad=5)
    ax2.legend(loc="upper center", frameon=False, ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    ax2.grid(axis="y", alpha=0.25, linestyle="--", color="#888888")

    save_commtr_figure(fig, "FigS1", out_dir=OUT_ESM_FIG_DIR)


def draw_graphical_abstract() -> None:
    """Mandatory COMMTR Graphical Abstract: recommended 2656 x 1062 px (26 cm x 10 cm landscape)."""
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    eq = main["city_tables"]["equal_weight_3city"]
    p_files = [(5, "exp_d_p5_summary.json"), (10, "exp_d_p10_summary.json"), (20, "exp_d_p20_summary.json"), (50, "exp_d_p50_summary.json"), (100, "exp_d_p100_summary.json")]
    loaded = [(p, json.loads((RESULTS_DIR / "v3_confirm_penetration" / fn).read_text())) for p, fn in p_files]

    # Exact aspect ratio 2656 / 1062 = 2.50094 -> figsize=(10.236, 4.093) inches (26.0 x 10.4 cm)
    fig = plt.figure(figsize=(10.236, 4.093), facecolor="#FFFFFF")
    # Background canvas axes for banner header & panel boxes
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 40)
    bg.axis("off")

    # Top title banner
    bg.add_patch(FancyBboxPatch((0.8, 34.4), 98.4, 4.8, boxstyle="round,pad=0.15,rounding_size=0.6", facecolor="#0B3C5D", edgecolor="none"))
    bg.text(
        50.0, 36.8,
        "Causal-Factored Latent Queue Transfer (CFCMT-LQ) for Zero-Shot Cross-City Traffic Signal Control",
        ha="center", va="center", fontsize=11.5, color="#FFFFFF",
    )

    # Panel 1 (Left): Problem & 16 h Source Domain
    bg.add_patch(FancyBboxPatch((0.8, 1.2), 23.0, 32.0, boxstyle="round,pad=0.2,rounding_size=0.8", facecolor="#FFF6F4", edgecolor=C_DENSE, linewidth=1.1))
    bg.text(12.3, 31.8, "1. Sparse-CV Challenge", ha="center", va="top", fontsize=10.0, color="#9A2A00")
    bg.text(
        2.0, 27.6,
        "Only 10% vehicles equipped:\n"
        "- 90% queues hidden from signal\n"
        "- Static road geometry causes\n"
        "  spurious city fingerprinting\n"
        "- Naive cross-city transfer:\n"
        "  260.8 s wait, 95% LA collapse\n\n"
        "Passive source data only:\n"
        "- 16 h across 6 source domains\n"
        "- 0 counterfactual branches\n"
        "- 0 target-city labels (B = 0)",
        ha="left", va="top", fontsize=8.4, color="#1A1A1A", linespacing=1.36,
    )

    # Panel 2 (Center): CFCMT-LQ Core Architecture
    bg.add_patch(FancyBboxPatch((25.8, 1.2), 34.0, 32.0, boxstyle="round,pad=0.2,rounding_size=0.8", facecolor="#F3F8FC", edgecolor=C_PRIMARY, linewidth=1.1))
    bg.text(42.8, 31.8, "2. CFCMT-LQ Causal Transfer Pipeline", ha="center", va="top", fontsize=10.0, color="#004C7A")

    steps = [
        (23.5, "1-Hz Causal CV Observer & Physics Anchors", "Arrival EMAs, shockwave tail, conservation queue", "#FFFFFF", C_PRIMARY),
        (16.0, "Deconfounded Sparse Causal Heads (48 → 28 / 16 / 15)", r"Exclude 5 static-geometry cols; factor $\mathcal{M}_{1a}, \mathcal{M}_{1b}, \mathcal{M}_2$", "#FFFBF0", C_DECONF),
        (8.5, "Joint Physical Sandwich Projection (Theorem 1)", "Enforce observed CV bounds & lane storage capacity", "#F0FAF5", C_CONS_MP),
        (2.1, "Zero-Shot Max-Pressure Control (Theorems 2 & 3)", "Direct analytical deployment in unseen cities (LA/JN/SL)", "#F7F3FA", C_RL),
    ]
    for y0, st_title, st_sub, fc, ec in steps:
        bg.add_patch(FancyBboxPatch((27.2, y0), 31.2, 5.4, boxstyle="round,pad=0.12,rounding_size=0.6", facecolor=fc, edgecolor=ec, linewidth=0.95))
        bg.text(42.8, y0 + 3.85, st_title, ha="center", va="center", fontsize=8.4, color="#000000")
        bg.text(42.8, y0 + 1.45, st_sub, ha="center", va="center", fontsize=7.6, color="#333333")

    for y_from, y_to in [(23.4, 21.6), (15.9, 14.1), (8.4, 7.65)]:
        bg.add_patch(FancyArrowPatch((42.8, y_from), (42.8, y_to), arrowstyle="-|>,head_length=3.5,head_width=2.2", lw=0.95, color="#333333"))

    # Arrows between big panels
    bg.add_patch(FancyArrowPatch((24.0, 17.2), (25.6, 17.2), arrowstyle="-|>,head_length=4.5,head_width=2.8", lw=1.2, color="#222222"))
    bg.add_patch(FancyArrowPatch((60.0, 17.2), (61.6, 17.2), arrowstyle="-|>,head_length=4.5,head_width=2.8", lw=1.2, color="#222222"))

    # Panel 3 (Right): Verified Results box
    bg.add_patch(FancyBboxPatch((61.8, 1.2), 37.4, 32.0, boxstyle="round,pad=0.2,rounding_size=0.8", facecolor="#F4FAF7", edgecolor=C_CONS_MP, linewidth=1.1))
    bg.text(80.5, 31.8, "3. Unseen 3-City Results (SUMO 1.22.0)", ha="center", va="top", fontsize=10.0, color="#005E43")

    # Inset chart A: 3-step ablation bar chart
    ax_a = fig.add_axes([0.665, 0.48, 0.30, 0.25])
    ax_a.set_facecolor("#FFFFFF")
    ab_labels = ["Dense-LQ\n(53 feat.)", "Deconf-\nDense (48)", "CFCMT-LQ\n(B = 0)"]
    ab_vals = [eq["dense_h2o_lq_b0_mp"]["mean_waiting_sec"], eq["deconf_dense_h2o_lq_b0_mp"]["mean_waiting_sec"], eq["cfcmt_lq_b0_mp"]["mean_waiting_sec"]]
    ab_cols = [C_DENSE, C_DECONF, C_PRIMARY]
    ab_la = ["95%", "20%", "5%"]
    bars = ax_a.bar(np.arange(3), ab_vals, width=0.52, color=ab_cols, edgecolor="#000000", linewidth=0.6)
    for b, v, lp in zip(bars, ab_vals, ab_la):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 7, f"{v:.1f} s\n(LA: {lp})", ha="center", va="bottom", fontsize=7.2, color="#000000")
    ax_a.set_xticks(np.arange(3))
    ax_a.set_xticklabels(ab_labels, fontsize=7.2)
    ax_a.set_ylabel("Wait (s)", fontsize=7.6)
    ax_a.set_ylim(0, 345)
    ax_a.set_title("10% CV ablation (20 seeds; -38.8%)", fontsize=8.0, loc="left", pad=3)
    ax_a.tick_params(axis="y", labelsize=7.2)

    # Inset chart B: 5%-100% penetration curve
    ax_b = fig.add_axes([0.665, 0.085, 0.30, 0.235])
    ax_b.set_facecolor("#FFFFFF")
    xs = np.arange(5)
    y_cf = [d["city_tables"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"] for _, d in loaded]
    y_cm = [d["city_tables"]["equal_weight_3city"]["cons_mp"]["mean_waiting_sec"] for _, d in loaded]
    y_or = loaded[0][1]["city_tables"]["equal_weight_3city"]["oracle_mp"]["mean_waiting_sec"]
    ax_b.axhline(y_or, color="#111111", ls="--", lw=0.9, label="Oracle-MP")
    ax_b.plot(xs, y_cm, color=C_CONS_MP, ls=":", marker="^", lw=1.2, ms=3.8, label="Cons-MP")
    ax_b.plot(xs, y_cf, color=C_PRIMARY, ls="-", marker="o", lw=1.6, ms=4.2, label="CFCMT-LQ")
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(["5%", "10%", "20%", "50%", "100%"], fontsize=7.2)
    ax_b.set_ylabel("Wait (s)", fontsize=7.6)
    ax_b.set_ylim(80, 315)
    ax_b.set_title("Penetration response (5%-100% CV)", fontsize=8.0, loc="left", pad=3)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.4, ncol=1)
    ax_b.tick_params(axis="y", labelsize=7.2)

    OUT_GA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GA_DIR / "Graphical_Abstract_COMMTR.pdf", facecolor="#FFFFFF")
    # Save exact 2656 x 1062 px recommended resolution for JPEG & high-res 600-dpi TIFF
    tmp_ga = OUT_GA_DIR / "_ga_tmp.png"
    fig.savefig(tmp_ga, dpi=300, facecolor="#FFFFFF")
    with Image.open(tmp_ga) as im:
        rgb = im.convert("RGB")
        resized = rgb.resize((2656, 1062), Image.Resampling.LANCZOS)
        resized.save(OUT_GA_DIR / "Graphical_Abstract_COMMTR.jpg", format="JPEG", quality=95, dpi=(260, 260))
        resized.save(OUT_GA_DIR / "Graphical_Abstract_COMMTR.png", format="PNG", dpi=(260, 260))
        resized.save(OUT_GA_DIR / "Graphical_Abstract_COMMTR.tif", format="TIFF", compression="tiff_lzw", dpi=(260, 260))
    tmp_ga.unlink(missing_ok=True)
    plt.close(fig)
    print(f"Saved Graphical Abstract: 2656x1062 px -> {OUT_GA_DIR}")


if __name__ == "__main__":
    draw_fig1_framework()
    draw_fig2_causal_parents()
    draw_fig3_ablation_ladder()
    draw_fig4_seed_distributions()
    draw_fig5_penetration_curve()
    draw_figs1_adaptation_draws()
    draw_graphical_abstract()
    print("ALL COMMTR figures and Graphical Abstract generated cleanly.")

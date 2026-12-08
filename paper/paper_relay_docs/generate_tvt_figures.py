"""Generate 6 publication-grade IEEE TVT vector figures strictly from audited Route-A JSON receipts.

Outputs:
- Vector PDFs directly into `paper/Haoming Li Version/figures/`
- Lightweight 110-DPI preview JPEGs into `paper/paper_relay_docs/fig_previews/` for visual QA
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

REPO = Path("/home/erzhu419/mine_code/CFCMT")
RESULTS_DIR = REPO / "experiments/tsc_latent_queue_transfer_20261203/results"
OUT_FIG_DIR = REPO / "paper/Haoming Li Version/figures"
PREVIEW_DIR = REPO / "paper/paper_relay_docs/fig_previews"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Colorblind-safe Okabe-Ito / IEEE palette
C_PRIMARY = "#0072B2"    # CFCMT-LQ B=0 MP
C_SECONDARY = "#56B4E9"  # CFCMT-LQ SAGP / FS
C_CONS_MP = "#009E73"    # Cons-MP
C_CONS_GP = "#2B8CBE"    # Cons-GP
C_CONS_SA = "#007755"    # Cons-SAGP
C_DECONF = "#E69F00"     # Deconfounded-Dense
C_DENSE = "#D55E00"      # Dense (with static geom)
C_PLAC = "#CC79A7"       # Source-Placebo
C_TO = "#8B0000"         # Target-Only
C_RL = "#7B3294"         # MPLight-CV
C_ORACLE = "#222222"     # Oracle-MP
C_GRAY = "#666666"


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(
        PREVIEW_DIR / f"{stem}.jpg",
        dpi=110,
        bbox_inches="tight",
        pad_inches=0.05,
        pil_kwargs={"quality": 82},
    )
    plt.close(fig)
    print(f"Saved {stem}.pdf and preview {stem}.jpg")


def draw_fig1_framework() -> None:
    """Fig. 1: End-to-end CFCMT-LQ architecture under sparse CV observation."""
    fig, ax = plt.subplots(figsize=(12.2, 4.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 41)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_c="#111111", ls="-", lw=1.25, title_fs=8.4, body_fs=7.6):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.32,rounding_size=0.85",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
        )
        ax.add_patch(p)
        if lines:
            ax.text(
                x + w / 2,
                y + h - 1.35,
                title,
                ha="center",
                va="top",
                fontsize=title_fs,
                fontweight="bold",
                color=title_c,
            )
            ax.text(
                x + w / 2,
                y + (h - 3.6) / 2 + 0.15,
                "\n".join(lines),
                ha="center",
                va="center",
                fontsize=body_fs,
                color="#1E1E1E",
                linespacing=1.28,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=title_c,
                linespacing=1.22,
            )

    def arrow(x1, y1, x2, y2, color="#333333", ls="-", lw=1.25):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.6,head_width=2.7",
            linewidth=lw,
            linestyle=ls,
            color=color,
            zorder=6,
        )
        ax.add_patch(arr)

    # Panel (a) 1-Hz Partial-CV Observer
    box(
        0.5, 3.6, 21.4, 34.4,
        "(a) 1-Hz Causal CV Observer",
        [
            r"Nested CV stream ($p_{\mathrm{CV}}=10\%$)",
            "CV-filtered scoring telemetry",
            r"• Arrival EMAs $\hat{\lambda}_{\ell,60},\,\hat{\lambda}_{\ell,300}$",
            r"• Shockwave tail $\hat{q}_{\mathrm{sw},\ell}$",
            r"• Conservation queue $\hat{q}_{\mathrm{cons},\ell}$",
            "• Sibling & 1-hop neighbor cues",
            r"• Anchors $a_\ell^{(h)},a_\ell^{(m)},a_\ell^{(o)}$",
        ],
        "#EEF6FB", C_PRIMARY, title_c="#004C7A", body_fs=7.8,
    )

    # Panel (b) Outer frame: Causal-Factored Mechanism Heads
    outer_b = FancyBboxPatch(
        (24.3, 3.6), 28.4, 34.4,
        boxstyle="round,pad=0.32,rounding_size=0.85",
        facecolor="#FFF9EE", edgecolor=C_DECONF, linewidth=1.25,
    )
    ax.add_patch(outer_b)
    ax.text(
        38.5, 36.8,
        "(b) Deconfounded Causal Heads",
        ha="center", va="top", fontsize=8.5, fontweight="bold", color="#8A5200",
    )
    ax.text(
        38.5, 33.7,
        "16 h passive source logs (6 domains, 0 branches)\n5 raw static-geometry features excluded",
        ha="center", va="top", fontsize=7.2, color="#444444", linespacing=1.22,
    )

    # Three parallel mechanism boxes (generous height & legible fonts)
    box(
        25.6, 23.0, 25.8, 5.5,
        r"$\mathcal{M}_{1a}$: Halted Residual $\delta_\ell^{(h)}$",
        [r"28 parents around anchor $a_\ell^{(h)}$"],
        "#FFFFFF", C_PRIMARY, title_c=C_PRIMARY, lw=1.05, title_fs=8.1, body_fs=7.5,
    )
    box(
        25.6, 16.4, 25.8, 5.5,
        r"$\mathcal{M}_{1b}$: Moving Residual $\delta_\ell^{(m)}$",
        [r"16 parents around anchor $a_\ell^{(m)}$"],
        "#FFFFFF", C_CONS_MP, title_c=C_CONS_MP, lw=1.05, title_fs=8.1, body_fs=7.5,
    )
    box(
        25.6, 9.8, 25.8, 5.5,
        r"$\mathcal{M}_{2}$: Down. Occ. Residual $\delta_\ell^{(o)}$",
        [r"15 parents around anchor $a_\ell^{(o)}$"],
        "#FFFFFF", C_PLAC, title_c="#8A3365", lw=1.05, title_fs=8.1, body_fs=7.5,
    )
    # Optional EB bar (two crisp lines, well inside border)
    box(
        25.6, 4.4, 25.8, 4.4,
        "Optional: Red-Gated EB Calibration\n(5% OOF gate; affine shrinkage)",
        [],
        "#F5F5F5", C_GRAY, title_c="#444444", ls="--", lw=1.0, title_fs=7.2,
    )

    # Panel (c) Joint Physical Sandwich Projection
    box(
        55.2, 3.6, 22.0, 34.4,
        "(c) Joint Sandwich Projection",
        [
            "Conditional feasibility (Thm. 1):",
            r"$\hat{h}_\ell \in [h_\ell^{\min},\,\max(h_\ell^{\min}, C_\ell-m_\ell^{\min})]$",
            r"$\hat{m}_\ell \in [m_\ell^{\min},\,\max(m_\ell^{\min}, C_\ell-\hat{h}_\ell)]$",
            r"$\hat{o}_{\mathrm{down},\ell} \in [o_{\mathrm{down},\ell}^{\min},\,100]$",
            r"$\hat{h}_\ell+\hat{m}_\ell \leq C_\ell$ when feasible",
            "Effective lane demand:",
            r"$\hat{q}_{\mathrm{eff},\ell}=1.35\hat{h}_\ell+0.35\hat{m}_\ell+0.025\hat{o}_{\mathrm{frac},\ell}$",
        ],
        "#EEF8F4", C_CONS_MP, title_c="#005E43", body_fs=7.5,
    )

    # Panel (d) Analytical Max-Pressure Control
    box(
        79.6, 3.6, 19.9, 34.4,
        "(d) Analytical Control",
        [
            r"Zero-shot deploy ($B=0$)",
            r"Zero target labels ($\Delta t=10\,$s)",
            "Primary: Max-Pressure",
            r"$a_i^\star=\arg\max_{a\in\mathcal{A}_i} P_i(a;\hat{q})$",
            "(Theorems 2 & 3)",
            "Shared safe clearance",
            "(min green, occ. all-red)",
        ],
        "#F4F0F8", C_RL, title_c="#4B1D5C", body_fs=7.8,
    )

    # Connecting arrows reaching directly into M1a/M1b/M2 inner borders
    arrow(22.2, 25.75, 25.4, 25.75, C_PRIMARY)
    arrow(22.2, 19.15, 25.4, 19.15, C_CONS_MP)
    arrow(22.2, 12.55, 25.4, 12.55, C_PLAC)
    arrow(53.1, 20.8, 54.9, 20.8, "#333333")
    arrow(77.5, 20.8, 79.3, 20.8, "#333333")

    # Feedback loop along bottom
    ax.plot([89.5, 89.5, 11.2, 11.2], [3.2, 0.9, 0.9, 3.0], color="#555555", lw=1.05, ls=":")
    arrow(11.2, 1.5, 11.2, 3.25, "#555555", lw=1.05)
    ax.text(
        50.4, 1.25,
        "Closed-loop microscopic traffic evolution (1-s step, 3,600-s horizon)",
        ha="center", va="bottom", fontsize=7.2, style="italic", color="#444444",
    )

    save_figure(fig, "fig1_framework")


def draw_fig2_causal_parents() -> None:
    """Fig. 2: Mechanism-specific causal parent factorization & offline 3-city RMSE."""
    audit = json.loads((RESULTS_DIR / "v3_pilot_dev/offline_model_audit.json").read_text())["by_family"]

    fig = plt.figure(figsize=(12.4, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.24)

    # --- Panel (a): Causal Parent Structure Schematic ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.axis("off")
    ax.set_title("(a) Deconfounded Parents ($28+16+15-9-2-1+1=48$)", pad=7)

    def pbox(x, y, w, h, title, body, fc, ec, tc="#111111", ls="-", lw=1.15, tfs=7.8, bfs=6.9):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.35,rounding_size=1.3",
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
            )
        )
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + (h - 6.6) / 2, body, ha="center", va="center", fontsize=bfs, color="#1E1E1E", linespacing=1.24)

    def parr(x1, y1, x2, y2, col="#444444", ls="-", lw=1.15):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>,head_length=4.2,head_width=2.4",
                linewidth=lw, linestyle=ls, color=col,
            )
        )

    # Excluded static geometry box (top left — wrapped cleanly inside margins)
    pbox(
        0.8, 76, 45.2, 23,
        "Excluded Static Geometry (5 cols)",
        r"$L_\ell,\;v_{\max,\ell},\;C_\ell,\;T_{\mathrm{ff},\ell},\;L_{\mathrm{down}}$"
        + "\nCity fingerprinting risk;\nused only in anchors & bounds",
        "#FDECEC", C_DENSE, tc="#9A2A00", ls="--", lw=1.15, tfs=7.6, bfs=6.8,
    )
    # Shared core box (top right — larger readable math)
    pbox(
        49.2, 76, 50.0, 23,
        "Shared Dynamic Core (9 cols)",
        r"$\hat{\lambda}_{\ell,60/300},\;\tau_{\mathrm{red}},\;\tau_{\mathrm{green}},\;\mathbf{1}_{\mathrm{green}},$"
        + "\n"
        + r"$t_{\mathrm{CV}},\;o_\ell^{\mathrm{CV}}/p_{\mathrm{CV}},\;\mathbf{1}_{\mathrm{CV}},\;p_{\mathrm{CV}}$",
        "#F2F4F8", "#445566", tc="#223344", tfs=7.6, bfs=7.3,
    )

    # 3 mechanism parent columns
    pbox(
        0.8, 28, 31.2, 39,
        r"$\mathcal{M}_{1a}$ Halted (28)",
        "• 9 shared w/ $\\mathcal{M}_{1b}$\n• Shockwave & cons.\n  anchors & cap ratio\n• Halt dist. ratios\n• CV wait sum/max\n• Sibling lane cues\n• 2 shared w/ $\\mathcal{M}_2$",
        "#EEF6FB", C_PRIMARY, tc="#004C7A", tfs=7.9, bfs=6.9,
    )
    pbox(
        34.4, 28, 30.8, 39,
        r"$\mathcal{M}_{1b}$ Moving (16)",
        "• 9 shared w/ $\\mathcal{M}_{1a}$\n• Moving & slow-only\n  CV counts (inv-$p$)\n• Mean speed ratio\n• Expected free-flow\n  moving count\n• 1-hop up-nb cues",
        "#EEF8F4", C_CONS_MP, tc="#005E43", tfs=7.9, bfs=6.9,
    )
    pbox(
        67.6, 28, 31.6, 39,
        r"$\mathcal{M}_{2}$ Down. Occ. (15)",
        "• Downstream CV\n  veh/halt/slow/occ\n• Down. shockwave &\n  cons. q + cap ratio\n• Down. speed, ages,\n  300-s arrival EMA\n• 1-hop down-nb q",
        "#FBF0F6", C_PLAC, tc="#8A3365", tfs=7.9, bfs=6.9,
    )

    # Bottom outputs
    pbox(0.8, 2.5, 31.2, 17, r"$\hat{h}_\ell$", "Sandwiched halted\nqueue (veh)", "#DCEEFB", C_PRIMARY, tc="#004C7A", tfs=8.4, bfs=6.9)
    pbox(34.4, 2.5, 30.8, 17, r"$\hat{m}_\ell$", "Sandwiched moving\ndemand (veh)", "#DCF3EA", C_CONS_MP, tc="#005E43", tfs=8.4, bfs=6.9)
    pbox(67.6, 2.5, 31.6, 17, r"$\hat{o}_{\mathrm{down},\ell}$", "Sandwiched down.\noccupancy (%)", "#F5DFEC", C_PLAC, tc="#8A3365", tfs=8.4, bfs=6.9)

    # Clean non-colliding blocked indicator strictly below Excluded box on left
    ax.plot([10.5, 10.5], [75.5, 69.8], color=C_DENSE, lw=1.2, ls=":")
    ax.plot([8.8, 12.2], [71.4, 74.0], color=C_DENSE, lw=1.4)
    ax.plot([8.8, 12.2], [74.0, 71.4], color=C_DENSE, lw=1.4)
    ax.text(13.2, 72.7, "Blocked", ha="left", va="center", fontsize=6.6, fontweight="bold", color=C_DENSE)

    # Clean arrows from Shared Dynamic Core to M1a, M1b, M2
    parr(60.0, 75.5, 25.0, 67.8, C_PRIMARY)
    parr(71.0, 75.5, 49.8, 67.8, C_CONS_MP)
    parr(83.5, 75.5, 83.5, 67.8, C_PLAC, ls="--")
    ax.text(85.2, 71.5, r"$p_{\mathrm{CV}}$", fontsize=7.0, color=C_PLAC, fontweight="bold")

    # Arrows to outputs
    parr(16.4, 27.5, 16.4, 20.3, C_PRIMARY)
    parr(49.8, 27.5, 49.8, 20.3, C_CONS_MP)
    parr(83.4, 27.5, 83.4, 20.3, C_PLAC)

    # --- Panel (b): Offline Holdout Estimation RMSE across 3 Cities ---
    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.40)
    cities = ["la", "jinan", "saltlake"]
    city_labels = ["Los Angeles", "Jinan", "Salt Lake City"]
    models = [
        ("cons_gp_estimator", "Cons-GP Physics", C_CONS_GP, "//"),
        ("source_placebo_lq_b0", "Source-Placebo", C_PLAC, ".."),
        ("cfcmt_lq_b0", "CFCMT-LQ (B=0)", C_PRIMARY, ""),
    ]
    x = np.arange(len(cities))
    w = 0.25

    ax1 = fig.add_subplot(gs_r[0, 0])
    for idx, (mkey, mlabel, col, hatch) in enumerate(models):
        vals = [audit[c][mkey]["q_eff_rmse"] for c in cities]
        bars = ax1.bar(
            x + (idx - 1) * w, vals, width=w, label=mlabel,
            color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch, alpha=0.92,
        )
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(city_labels)
    ax1.set_ylabel(r"$q_{\mathrm{eff}}$ RMSE (veh-eq)")
    ax1.set_ylim(0, 9.2)
    ax1.set_title("(b) Offline Cross-City Latent State RMSE ($p_{\\mathrm{CV}}=10\\%$)", pad=7)
    ax1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), columnspacing=0.8, handlelength=1.4, fontsize=7.3)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    ax2 = fig.add_subplot(gs_r[1, 0])
    for idx, (mkey, mlabel, col, hatch) in enumerate(models):
        vals = [audit[c][mkey]["down_occ_rmse"] for c in cities]
        bars = ax2.bar(
            x + (idx - 1) * w, vals, width=w,
            color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch, alpha=0.92,
        )
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(city_labels)
    ax2.set_ylabel(r"Down. Occ. RMSE (%)")
    ax2.set_ylim(0, 11.4)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    save_figure(fig, "fig2_causal_parents")


def draw_fig3_ablation_ladder() -> None:
    """Fig. 3: Near-factorial 3-step ablation ladder (20 seeds) & Cohort B replication paired savings."""
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    eq = main["city_tables"]["equal_weight_3city"]
    rows = main["rows"]

    def la_collapse_count(pol: str) -> int:
        return sum(
            1
            for r in rows
            if r["policy"] == pol and r["family"] == "la" and float(r["completion_ratio"]) < 0.50
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.05), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.42})

    # --- Panel (a): Near-Factorial Ablation Ladder under Pure Max-Pressure ---
    arms = [
        ("target_only_lq_fs30m_mp", "Target-Only\n(FS-30m, MP)", C_TO),
        ("dense_h2o_lq_b0_mp", "Dense-LQ\n(53 feat., MP)", C_DENSE),
        ("source_placebo_lq_b0_mp", "Source-Placebo\n(MP)", C_PLAC),
        ("deconf_dense_h2o_lq_b0_mp", "Deconf-Dense\n(48 feat., MP)", C_DECONF),
        ("cons_mp", "Cons-MP\n(Physics)", C_CONS_MP),
        ("cfcmt_lq_b0_mp", "CFCMT-LQ\n(B=0, MP)", C_PRIMARY),
    ]
    y_pos = np.arange(len(arms))
    waits = [eq[k]["mean_waiting_sec"] for k, _, _ in arms]
    cols = [c for _, _, c in arms]
    col_cnts = [la_collapse_count(k) for k, _, _ in arms]

    bars = ax1.barh(y_pos, waits, height=0.58, color=cols, edgecolor="#222222", linewidth=0.65, alpha=0.92, zorder=2)
    oracle_w = eq["oracle_mp"]["mean_waiting_sec"]
    ax1.axvline(oracle_w, color=C_ORACLE, linestyle="--", linewidth=1.2, zorder=3)
    # Place Oracle-MP label cleanly in top whitespace above CFCMT-LQ bar
    ax1.text(
        oracle_w, 5.62,
        f"Oracle-MP ({oracle_w:.1f} s)",
        fontsize=7.2, fontweight="bold", color=C_ORACLE, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#888888", lw=0.7),
    )

    for i, (b, w_val, cc) in enumerate(zip(bars, waits, col_cnts)):
        pct = int(round(100 * cc / 20))
        fw = "bold" if i == len(arms) - 1 else "normal"
        ax1.text(
            w_val + 8.0,
            b.get_y() + b.get_height() / 2,
            f"{w_val:.1f} s  [LA: {cc}/20 ({pct}%)]",
            va="center", ha="left", fontsize=7.3, fontweight=fw, color="#111111",
        )

    # Clean non-overlapping summary callout box in the open top-right whitespace (x=420..650, y=3.3..5.4)
    ax1.text(
        438, 4.35,
        "3-Step Factorial Gain:\n"
        r"• Geom. deconf.: $-62.9\,$s" + "\n"
        r"  (LA col: $19/20 \rightarrow 4/20$)" + "\n"
        r"• Causal factoring: $-38.4\,$s" + "\n"
        r"  (LA col: $4/20 \rightarrow 1/20$)",
        ha="left", va="center", fontsize=6.9, color="#1E1E1E", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF5", ec=C_DECONF, lw=0.9),
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _ in arms])
    ax1.set_xlabel("Three-City Equal-Weight Mean Waiting Time (s) $\\downarrow$")
    ax1.set_xlim(0, 680)
    ax1.set_ylim(-0.55, 6.25)
    ax1.set_title("(a) Near-Factorial Ablation Under Pure Max-Pressure (20 Seeds)", pad=7)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")

    # --- Panel (b): Unseen Replication Cohort B Paired Waiting-Time Differences ---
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
    ax2.axvline(0.0, color="#333333", linewidth=1.05, linestyle="--", zorder=1)

    for i, (ckey, clbl) in enumerate(comp_specs):
        rec = sub_b[ckey]["mean_waiting_sec"]
        mean_d = float(rec["mean_diff"])
        lo, hi = float(rec["ci95"][0]), float(rec["ci95"][1])
        hp = float(rec["holm_p"])
        sig = hp < 0.05
        col = C_PRIMARY if sig else "#666666"
        ax2.errorbar(
            mean_d, i,
            xerr=[[mean_d - lo], [hi - mean_d]],
            fmt="o" if sig else "s",
            color=col, ecolor=col, elinewidth=1.45, capsize=3.0, markersize=5.2, zorder=3,
        )
        p_txt = f"p={hp:.4f}*" if hp >= 0.0005 and sig else (f"p<0.001*" if sig else f"p={hp:.3f}")
        # Uniform right-hand aligned label column strictly clear of x=0 dashed line
        ax2.text(
            12.0, i,
            f"{mean_d:+.1f} s ({p_txt})",
            va="center", ha="left", fontsize=7.0,
            color=col, fontweight="bold" if sig else "normal",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in comp_specs])
    ax2.set_xlabel(r"Paired $\Delta$ Waiting: CFCMT-LQ ($B{=}0$, MP) $-$ Baseline (s)")
    ax2.set_xlim(-400, 215)
    ax2.set_title("(b) Unseen Replication Cohort B (10 Seeds; 6/8 Holm $p<0.05$)", pad=7)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    save_figure(fig, "fig3_ablation_ladder")


def draw_fig4_seed_distributions() -> None:
    """Fig. 4: 20-seed per-city waiting-time distributions highlighting LA heavy-tailed bistability."""
    main = json.loads((RESULTS_DIR / "v3_confirm_virgin_20seed/closed_loop_summary.json").read_text())
    rows = main["rows"]

    policies = [
        ("oracle_mp", "Oracle-MP\n(Full Obs.)", C_ORACLE),
        ("cfcmt_lq_b0_mp", "CFCMT-LQ\n(B=0, MP)", C_PRIMARY),
        ("cons_sagp", "Cons-SAGP", C_CONS_SA),
        ("cons_gp", "Cons-GP", C_CONS_GP),
        ("cons_mp", "Cons-MP", C_CONS_MP),
        ("deconf_dense_h2o_lq_b0_mp", "Deconf-Dense", C_DECONF),
        ("mplight_cv_ep16", "MPLight-CV\n(16 ep., 10s)", C_RL),
        ("dense_h2o_lq_b0_mp", "Dense-LQ", C_DENSE),
        ("target_only_lq_fs30m_mp", "Target-Only\n(FS-30m)", C_TO),
    ]

    def seed_series(city: str, pol: str) -> tuple[list[int], list[float], list[float]]:
        by_s: dict[int, list[dict]] = {}
        for r in rows:
            if r["family"] == city and r["policy"] == pol:
                by_s.setdefault(int(r["seed"]), []).append(r)
        seeds = sorted(by_s)
        waits = [float(np.mean([x["mean_waiting_sec"] for x in by_s[s]])) for s in seeds]
        comps = [float(np.mean([x["completion_ratio"] for x in by_s[s]])) for s in seeds]
        return seeds, waits, comps

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.25), sharey=True, gridspec_kw={"wspace": 0.14})
    city_meta = [
        ("la", "(a) Los Angeles $1\\times 4$ Arterial (Bistable Regime)", 2720, 2670),
        ("jinan", "(b) Jinan $3\\times 4$ Grid (3 Regimes Avg.)", 195, 191),
        ("saltlake", "(c) Salt Lake Dual Corridors (2 Corridors Avg.)", 64, 62.5),
    ]
    rng = np.random.default_rng(20261204)

    for ax, (city, title, xmax, label_x) in zip(axes, city_meta):
        if city == "la":
            ax.axvspan(486.6, xmax, color="#FDECEC", alpha=0.55, zorder=0)
            ax.axvline(486.6, color=C_DENSE, linestyle=":", linewidth=1.0, zorder=1)
            ax.text(530, 0.35, "Collapse regime\n(comp $<50\\%$)", fontsize=6.9, color="#9A2A00", va="center")
            ax.text(label_x, -0.52, "Col.", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color="#444444")
        else:
            ax.text(label_x, -0.52, "Mean", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color="#444444")

        for i, (pol, lbl, col) in enumerate(policies):
            seeds, waits, comps = seed_series(city, pol)
            if not waits:
                continue
            mean_w = float(np.mean(waits))
            med_w = float(np.median(waits))
            ax.barh(i, mean_w, height=0.54, color=col, alpha=0.28, edgecolor=col, linewidth=0.9, zorder=2)
            ax.plot([med_w, med_w], [i - 0.27, i + 0.27], color="#111111", linewidth=1.6, zorder=4)

            jit = rng.uniform(-0.18, 0.18, size=len(waits))
            for s, wv, cp, jv in zip(seeds, waits, comps, jit):
                is_b = (s % 100) >= 11
                is_col = (city == "la") and (cp < 0.50)
                mk = "^" if is_b else "o"
                fc = "#CC0000" if is_col else col
                ec = "#111111" if is_col else "#FFFFFF"
                ax.scatter(wv, i + jv, s=16 if not is_col else 22, marker=mk, facecolor=fc, edgecolor=ec, linewidth=0.45, alpha=0.88, zorder=5)

            if city == "la":
                n_col = sum(1 for cp in comps if cp < 0.50)
                ax.text(
                    label_x, i, f"{n_col}/{len(comps)}",
                    va="center", ha="right", fontsize=7.1,
                    fontweight="bold" if pol == "cfcmt_lq_b0_mp" else "normal",
                    color="#9A2A00" if n_col >= 4 else "#111111",
                )
            else:
                ax.text(
                    label_x, i, f"{mean_w:.1f}",
                    va="center", ha="right", fontsize=7.0,
                    fontweight="bold" if pol == "cfcmt_lq_b0_mp" else "normal",
                    color="#111111",
                )

        ax.set_xlim(0, xmax)
        ax.set_xlabel("Mean Waiting Time (s) $\\downarrow$")
        ax.set_title(title, pad=11)
        ax.grid(axis="x", alpha=0.25, linestyle="--")

    axes[0].set_yticks(np.arange(len(policies)))
    axes[0].set_yticklabels([lbl for _, lbl, _ in policies])
    axes[0].invert_yaxis()

    handles = [
        Line2D([0], [0], color="#111111", lw=1.6, label="Seed median (bars = city mean)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=5.5, label="Cohort A seed (1–10)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", markersize=5.5, label="Cohort B seed (11–20)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CC0000", markeredgecolor="#111111", markersize=5.5, label="LA collapse (comp < 50%)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.52, -0.06))

    save_figure(fig, "fig4_seed_distributions")


def draw_fig5_penetration_curve() -> None:
    """Fig. 5: Nested 5-level CV penetration curve (5%-100%) across 3-city composite and each city."""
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
        ("cfcmt_lq_b0_mp", "CFCMT-LQ (B=0, MP) [Primary]", C_PRIMARY, "-", "o", 2.2),
        ("cfcmt_lq_b0_sagp", "CFCMT-LQ (B=0, SAGP)", C_SECONDARY, "--", "s", 1.5),
        ("cons_mp", "Cons-MP (Physics)", C_CONS_MP, ":", "^", 1.5),
        ("cons_gp", "Cons-GP (Physics)", C_DECONF, "-.", "D", 1.4),
        ("cons_sagp", "Cons-SAGP (Physics)", C_PLAC, (0, (3, 1, 1, 1)), "v", 1.4),
    ]

    panels = [
        ("equal", "(a) Three-City Composite", True),
        ("la", "(b) Los Angeles Arterial", False),
        ("jinan", "(c) Jinan $3\\times 4$ Grid", False),
        ("saltlake", "(d) Salt Lake Corridors", False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.55), gridspec_kw={"wspace": 0.28})

    for ax, (pkey, title, is_eq) in zip(axes, panels):
        ax.axvspan(-0.25, 2.25, color="#F3F7FA", alpha=0.75, zorder=0)
        oracle_val = (
            loaded[0][1]["city_tables"]["equal_weight_3city"]["oracle_mp"]["mean_waiting_sec"]
            if is_eq
            else loaded[0][1]["city_tables"]["by_city"][pkey]["oracle_mp"]["mean_waiting_sec"]
        )
        ax.axhline(oracle_val, color=C_ORACLE, linestyle="--", linewidth=1.15, label="Oracle-MP (Full Obs.)", zorder=1)

        for pol, lbl, col, ls, mk, lw in series_specs:
            ys = [
                (d["city_tables"]["equal_weight_3city"][pol]["mean_waiting_sec"] if is_eq else d["city_tables"]["by_city"][pkey][pol]["mean_waiting_sec"])
                for _, d in loaded
            ]
            ax.plot(x, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.8, label=lbl, zorder=3 if pol == "cfcmt_lq_b0_mp" else 2)
            if is_eq and pol == "cfcmt_lq_b0_mp":
                # Cleanly offset labels clear of all curve segments
                ax.annotate(
                    f"{ys[0]:.1f}", (x[0], ys[0]),
                    textcoords="offset points", xytext=(3, 4), ha="left",
                    fontsize=7.2, color=C_PRIMARY, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92),
                )
                ax.annotate(
                    f"{ys[-1]:.1f}", (x[-1], ys[-1]),
                    textcoords="offset points", xytext=(-20, 8),
                    fontsize=7.0, color=C_PRIMARY, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.85),
                )

        if is_eq:
            ax.set_ylim(78, 305)
            ax.text(
                0.08, oracle_val - 5.5,
                f"Oracle-MP: {oracle_val:.1f} s",
                fontsize=7.0, color=C_ORACLE, va="top",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(x_lbls)
        ax.set_xlabel(r"CV Penetration $p_{\mathrm{CV}}$")
        ax.set_title(title, pad=6)
        ax.grid(True, alpha=0.25, linestyle="--")

    axes[0].set_ylabel("Mean Waiting Time (s) $\\downarrow$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.14), columnspacing=1.3)

    save_figure(fig, "fig5_penetration_curve")


def draw_fig6_adaptation_draws() -> None:
    """Fig. 6: Experiment C multi-draw adaptation robustness vs zero-shot B=0 and Target-Only."""
    draws = [
        json.loads((RESULTS_DIR / f"v3_confirm_3draws/draw_d{i}_summary.json").read_text())
        for i in (0, 1, 2)
    ]
    p10 = json.loads((RESULTS_DIR / "v3_confirm_penetration/exp_d_p10_summary.json").read_text())
    b0_mp_ref = float(p10["city_tables"]["equal_weight_3city"]["cfcmt_lq_b0_mp"]["mean_waiting_sec"])
    b0_sagp_ref = float(p10["city_tables"]["equal_weight_3city"]["cfcmt_lq_b0_sagp"]["mean_waiting_sec"])

    pols = [
        ("cfcmt_lq_fs30m_mp", "CFCMT-LQ\nFS-30m MP", C_PRIMARY),
        ("cfcmt_lq_fs60m_sagp", "CFCMT-LQ\nFS-60m SAGP", C_SECONDARY),
        ("target_only_lq_fs30m_mp", "Target-Only\nFS-30m MP", C_DENSE),
        ("target_only_lq_fs30m_sagp", "Target-Only\nFS-30m SAGP", C_TO),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.06, 1.06], "wspace": 0.28})
    x = np.arange(len(pols))
    draw_markers = ["o", "s", "^"]

    # Panel (a): Mean +/- Between-Draw SD and individual draw points
    for i, (pk, lbl, col) in enumerate(pols):
        draw_vals = [float(d["city_tables"]["equal_weight_3city"][pk]["mean_waiting_sec"]) for d in draws]
        m_val = float(np.mean(draw_vals))
        sd_val = float(np.std(draw_vals, ddof=1))
        ax1.bar(i, m_val, width=0.48, color=col, alpha=0.28, edgecolor=col, linewidth=1.0, zorder=2)
        ax1.errorbar(i, m_val, yerr=sd_val, fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4.5, zorder=3)
        offsets = [-0.13, 0.0, 0.13]
        for dv, off, mk in zip(draw_vals, offsets, draw_markers):
            ax1.scatter(i + off, dv, s=28, marker=mk, facecolor=col, edgecolor="#111111", linewidth=0.55, zorder=5)
        ax1.text(i, max(draw_vals) + 12.0, f"{m_val:.1f} s\n(SD {sd_val:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if i == 0 else "normal")

    ax1.axhline(b0_mp_ref, color=C_PRIMARY, linestyle="--", linewidth=1.25)
    ax1.axhline(b0_sagp_ref, color=C_SECONDARY, linestyle=":", linewidth=1.25)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=7.4)
    ax1.set_ylabel("Three-City Mean Waiting Time (s) $\\downarrow$")
    ax1.set_ylim(100, 392)
    ax1.set_title("(a) Mean $\\pm$ Between-Draw SD Across 3 Independent Draws", pad=7)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    ax1.annotate(
        r"$3.20\times$ lower SD" + "\n(matched 30m MP)",
        xy=(0.18, 214), xytext=(0.95, 348),
        ha="center", fontsize=7.1, fontweight="bold", color="#004C7A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FB", ec=C_PRIMARY, lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C_PRIMARY, lw=1.0),
    )

    h1 = [
        Line2D([0], [0], color=C_PRIMARY, ls="--", lw=1.25, label=f"Zero-Shot B=0 MP ({b0_mp_ref:.1f} s)"),
        Line2D([0], [0], color=C_SECONDARY, ls=":", lw=1.25, label=f"Zero-Shot B=0 SAGP ({b0_sagp_ref:.1f} s)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#111111", ms=5, label="Draw d0"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markeredgecolor="#111111", ms=5, label="Draw d1"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", markeredgecolor="#111111", ms=5, label="Draw d2"),
    ]
    ax1.legend(handles=h1, loc="lower left", fontsize=6.6, frameon=True, facecolor="#FFFFFF", framealpha=0.92, ncol=2)

    # Panel (b): LA Collapsing Cells by Draw (/10 per draw, /30 total) — generous vertical headroom
    w = 0.23
    draw_cols = ["#4E79A7", "#F28E2B", "#E15759"]
    for j in range(3):
        cnts = []
        for pk, _, _ in pols:
            c = sum(
                1
                for r in draws[j]["rows"]
                if r["policy"] == pk and r["family"] == "la" and float(r["completion_ratio"]) < 0.50
            )
            cnts.append(c)
        bars = ax2.bar(x + (j - 1) * w, cnts, width=w, color=draw_cols[j], edgecolor="#222222", linewidth=0.55, label=f"Draw $d_{j}$ (/10)", alpha=0.90)
        for b, c in zip(bars, cnts):
            ax2.text(b.get_x() + b.get_width() / 2, c + 0.22, str(c), ha="center", va="bottom", fontsize=7.0)

    for i, (pk, _, _) in enumerate(pols):
        tot = sum(
            1
            for d in draws
            for r in d["rows"]
            if r["policy"] == pk and r["family"] == "la" and float(r["completion_ratio"]) < 0.50
        )
        pct = 100.0 * tot / 30.0
        ax2.text(
            i, 12.15,
            f"Total: {tot}/30\n({pct:.1f}%)",
            ha="center", va="center", fontsize=7.0,
            fontweight="bold" if i == 0 else "normal",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#888888", lw=0.65),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=7.3)
    ax2.set_ylabel("LA Collapsing Seeds per Draw (comp $<50\\%$)")
    ax2.set_ylim(0, 14.8)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_title("(b) LA Collapse Counts Across 30 Draw–Seed Runs (0 in JN/SL)", pad=7)
    ax2.legend(loc="upper center", frameon=False, ncol=3, fontsize=7.2, bbox_to_anchor=(0.5, 1.01))
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    save_figure(fig, "fig6_adaptation_draws")


if __name__ == "__main__":
    draw_fig1_framework()
    draw_fig2_causal_parents()
    draw_fig3_ablation_ladder()
    draw_fig4_seed_distributions()
    draw_fig5_penetration_curve()
    draw_fig6_adaptation_draws()
    print("All 6 IEEE TVT figures regenerated cleanly.")

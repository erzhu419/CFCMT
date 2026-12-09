"""Generate filled official ETS-Data Replication Package Explanatory File (.docx)
and formal COMMTR Cover Letter (.docx + .md).
"""

from __future__ import annotations

import copy
import zipfile
from pathlib import Path
from lxml import etree

REPO = Path("/home/erzhu419/mine_code/CFCMT")
ETS_TPL = Path("/mnt/c/Users/erzhu/.gemini/antigravity/brain/db681eba-4c37-4746-9ff6-073d1097481a/.user_uploaded/media_1796775831783_a39a1a37.docx")
OUT_ETS_DOCX = REPO / "paper/COMMTR_Submission_20261209/04_Replication_Package/Replication_Explanatory_File_COMMTR.docx"
OUT_CL_DOCX = REPO / "paper/COMMTR_Submission_20261209/05_Submission_Guide/Cover_Letter_COMMTR.docx"
OUT_CL_MD = REPO / "paper/COMMTR_Submission_20261209/05_Submission_Guide/Cover_Letter_COMMTR.md"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
W = f"{{{W_NS}}}"


def make_rPr(font="Times New Roman", sz_half_pt=22, bold=False, italic=False, color=None) -> etree._Element:
    rPr = etree.Element(f"{W}rPr")
    rf = etree.SubElement(rPr, f"{W}rFonts")
    for k in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf.set(f"{W}{k}", font)
    if bold:
        etree.SubElement(rPr, f"{W}b")
        etree.SubElement(rPr, f"{W}bCs")
    if italic:
        etree.SubElement(rPr, f"{W}i")
        etree.SubElement(rPr, f"{W}iCs")
    if color:
        c = etree.SubElement(rPr, f"{W}color")
        c.set(f"{W}val", color)
    for tag in ("sz", "szCs"):
        e = etree.SubElement(rPr, f"{W}{tag}")
        e.set(f"{W}val", str(sz_half_pt))
    return rPr


def make_p(runs: list[tuple[str, bool, bool]], font="Times New Roman", sz_half_pt=21, jc="both",
           space_before=0, space_after=100, line=255, left_indent=0, hanging=0) -> etree._Element:
    p = etree.Element(f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    sp = etree.SubElement(pPr, f"{W}spacing")
    sp.set(f"{W}before", str(space_before))
    sp.set(f"{W}after", str(space_after))
    sp.set(f"{W}line", str(line))
    sp.set(f"{W}lineRule", "auto")
    if left_indent or hanging:
        ind = etree.SubElement(pPr, f"{W}ind")
        if left_indent:
            ind.set(f"{W}left", str(left_indent))
        if hanging:
            ind.set(f"{W}hanging", str(hanging))
    jce = etree.SubElement(pPr, f"{W}jc")
    jce.set(f"{W}val", jc)
    for txt, b, it in runs:
        r = etree.SubElement(p, f"{W}r")
        r.append(make_rPr(font=font, sz_half_pt=sz_half_pt, bold=b, italic=it))
        t = etree.SubElement(r, f"{W}t")
        t.set(f"{{{XML_NS}}}space", "preserve")
        t.text = txt
    return p


def build_ets_explanatory_file() -> None:
    with zipfile.ZipFile(ETS_TPL, "r") as zin:
        files = {n: zin.read(n) for n in zin.namelist()}

    doc = etree.fromstring(files["word/document.xml"])
    body = doc.find(f"{W}body")
    # Preserve P[0] (ETS-Data logo) and P[1] (Title "Replication package explanatory file") and final sectPr
    logo_p = copy.deepcopy(body[0])
    title_p = copy.deepcopy(body[1])
    sectPr = copy.deepcopy(body.find(f"{W}sectPr"))

    for ch in list(body):
        body.remove(ch)

    body.append(logo_p)
    body.append(title_p)

    # Metadata block
    meta_rows = [
        ("Journal title: ", "Communications in Transportation Research (COMMTR, ISSN: 2097-5023)"),
        ("Manuscript title: ", "Causal-factored latent queue transfer for zero-shot cross-city traffic signal control under sparse connected-vehicle observation"),
        ("Manuscript ID: ", "[To be assigned upon initial ScholarOne submission]"),
        ("Authors: ", "Yifan Zhang (co-first), Haoming Li (co-first), Liang Zheng (corresponding author, zhengliang@csu.edu.cn), Qifan Zhang"),
    ]
    for lbl, val in meta_rows:
        body.append(make_p([(lbl, True, False), (val, False, False)], sz_half_pt=21, jc="left", space_before=30, space_after=60, line=240))

    body.append(make_p([("For COMMTR article (Data and Code Disclosure and Sharing Policy Compliance)", True, False)], sz_half_pt=22, jc="left", space_before=140, space_after=60))
    body.append(make_p(
        [(
            "This replication package contains no proprietary, confidential, or human-subject restricted materials. "
            "All source code, microscopic SUMO 1.22.0 benchmark scenarios, sealed evaluation ledgers, unit tests, "
            "and automated table/figure reproduction scripts are openly provided so COMMTR replication editors and readers "
            "can independently verify every table, statistical test, and figure in both the main manuscript and the "
            "Electronic Supplementary Material (ESM).",
            False, False,
        )],
        sz_half_pt=20, jc="both", space_after=100,
    ))

    sections = [
        (
            "Replication package access: ",
            "The complete self-contained replication package (source code, 14 SUMO 1.22.0 scenarios, 33 sealed JSON/Markdown "
            "evaluation ledgers, 25 unit tests, and one-command verification/plotting scripts) is publicly accessible on GitHub at "
            "https://github.com/erzhu419/CFCMT (branch: auto/route-a-latent-queue; submission folder: "
            "paper/COMMTR_Submission_20261209/04_Replication_Package/CFCMT_LQ_COMMTR_Replication_Package). "
            "In strict compliance with COMMTR's Data and Code Policy, the complete full-scale archival package—additionally containing "
            "all 29 pre-generated source/target NumPy datasets (.npz, 666 MB) and all 128 trained HistGradientBoostingRegressor model "
            "artifacts (.pkl, 200 MB)—is prepared for direct deposition in the ETS-Data repository (https://ets-data.sciopen.com; "
            "permanent DOI: https://doi.org/10.26599/ETSD.XXXX.XXXXXXX, to be populated immediately upon ETS-Data upload and prior to final acceptance). "
            "No registration or commercial license is required to access or execute any component.",
        ),
        (
            "Data description: ",
            "All data originate from deterministic open-source microscopic traffic simulations in Eclipse SUMO 1.22.0 using public urban "
            "benchmarks (RESCO, LibSignal, and CityFlow: Hangzhou 4x4 grid, Hangzhou heterogeneous peak, Atlanta 1x5 arterial, Cologne 1 and 3, "
            "Ingolstadt 7, RESCO grid4x4 and arterial4x4, Los Angeles 1x4 arterial, and Jinan 3x4 grid across three demand regimes) paired with "
            "two real-world Salt Lake City weekday evening-peak corridors (400S/200W and State/University, 17:00–18:00, calibrated from 65 Q1 2023 "
            "public UDOT detector weekdays). The replication package provides three data tiers: "
            "(1) data/sumo_scenarios/ (11.68 MB uncompressed, 14 complete .sumocfg/.net.xml/.rou.xml network folders enabling full end-to-end "
            "simulation from scratch); "
            "(2) data/results/ (33 sealed JSON and Markdown ledgers, ~2.5 MB, storing all 5,520 distinct evaluation cells / 6,000 logged records, "
            "per-seed trajectories, offline RMSE audits, and pre-registered Holm-adjusted block sign-flip / bootstrap statistics, sufficient to "
            "reproduce 100% of Tables 1–3, Tables S1–S5, Figs. 1–5, Fig. S1, and the Graphical Abstract in under 10 seconds); and "
            "(3) in the full ETS-Data archival upload, data/datasets/ (29 compressed .npz feature/label arrays spanning 5 CV penetrations "
            "p_CV in {5%, 10%, 20%, 50%, 100%} and 3 independent Exp C adaptation draws d0, d1, d2; 560,028 source lane-epoch rows at 10% CV) "
            "and data/models/ (128 .pkl model bundles across all 8 configurations). File-level SHA-256 checksums are recorded in data/DATA_MANIFEST.json.",
        ),
        (
            "Code description: ",
            "Recommended environment: Ubuntu 22.04 LTS (or any Linux/WSL2/macOS system), Python 3.10+, CPU-only (no GPU required; 16 GB RAM "
            "sufficient for full pipeline; 4 GB RAM sufficient for ledger verification and figure reproduction). Core Python packages (exact versions "
            "pinned in requirements.txt and environment.yml): numpy >= 1.24, scipy >= 1.10, scikit-learn >= 1.3 (HistGradientBoostingRegressor), "
            "matplotlib >= 3.7, Pillow >= 10.0, pytest >= 7.4, and Eclipse SUMO 1.22.0 (traci / libsumo). "
            "Directory structure under code/: cfcmt_lq_model.py (48-feature deconfounded causal parent masks, physical anchors Eqs. (7)–(9), "
            "joint physical sandwich projection Eqs. (10)–(12), Red-Gated EB affine calibration Eq. (15)), lane_features.py (1-Hz causal CV observer, "
            "nested hash Eq. (1), shockwave & conservation queues Eqs. (2)–(5)), route_a_pipeline.py (data collection, source fitting, closed-loop "
            "evaluation, Exp C & Exp D orchestrator), scenario_registry.py (14-scenario resolver & disjoint seed guards), stage0_dev_diagnostic.py "
            "(Stage-0 diagnostic), stats_audit.py (paired block sign-flip, step-down Holm correction, 10,000-draw block-bootstrap CIs, Wilcoxon checks), "
            "cf_h2o/sumo_runtime.py (portable SUMO runner), and tests/ (25 automated unit & regression tests).",
        ),
        (
            "Simulation software description: ",
            "All microscopic traffic simulations execute strictly in Eclipse SUMO 1.22.0 (open-source, https://eclipse.dev/sumo/) with 1-s physical "
            "integration steps, 10-s signal decision epochs, 3,600-s episode horizon (60-s warmup), and --time-to-teleport -1 (zero automatic vehicle "
            "teleports verified across all 6,000 logged records). All 14 scenario configuration folders (.sumocfg, .net.xml, .rou.xml) are bundled "
            "directly inside data/sumo_scenarios/. To rerun the complete simulation, offline training, and closed-loop evaluation pipeline from scratch "
            "using the bundled scenarios, execute: bash scripts/run_full_sumo_pipeline.sh --p-cv 0.10 --workers 8. Individual stages (collect_source, "
            "collect_target_adapt, train_models, eval_closed_loop) can also be invoked independently via python3 -m experiments.tsc_latent_queue_transfer_20261203.route_a_pipeline.",
        ),
        (
            "Experiment design description: ",
            "The experimental study follows a pre-registered multi-city disjoint-seed protocol (documented in Table S1 of the ESM): "
            "(1) Source training bank: 16 passive 1-h rollouts across 6 source domains (8 scenarios x 2 source seeds; 0 counterfactual branching). "
            "(2) Development & adaptation seeds: 2 separate development seeds strictly reserved for pre-confirmation design, and 2 separate target "
            "adaptation seeds (plus 3 disjoint 2-seed draws d0, d1, d2 in Experiment C) for optional Red-Gated EB calibration. "
            "(3) Held-out confirmation: 20 unseen target seeds per city across 3 unseen cities (Los Angeles 1x4, Jinan 3x4 x 3 demand regimes, "
            "Salt Lake City x 2 corridors) split into Cohort A (seeds 1–10, matched to frozen sensor-matched DRL baselines MPLight-CV and "
            "Trans-MPLight-CV) and Cohort B (seeds 11–20, disjoint unseen replication). "
            "(4) Four experiments totaling 5,520 distinct cells (6,000 logged records): Exp A/B main 20-seed 25-policy benchmark & sequential ablation "
            "(2,880 cells), Exp C three-draw adaptation robustness (720 cells), and Exp D nested 5-level CV penetration sweep p_CV in "
            "{5%, 10%, 20%, 50%, 100%} on Cohort A (2,400 rows; 1,920 non-overlapping). Pre-registered statistical inference evaluates three confirmatory "
            "families with step-down Holm correction (alpha = 0.05) and 10,000-draw paired block-bootstrap 95% CIs.",
        ),
        (
            "Others (Step-by-step verification and artifact-to-paper mapping): ",
            "Fast verification (< 10 seconds, CPU-only, no SUMO required): "
            "Step 1: pip install -r requirements.txt. "
            "Step 2: pytest code/experiments/tsc_latent_queue_transfer_20261203/tests/ (verifies 25/25 unit tests covering physical sandwich feasibility, "
            "48-feature static-geometry exclusion, nested CV hashing, and Red-Gated EB OOF admission). "
            "Step 3: python3 scripts/reproduce_all_tables_and_figures.py — reads data/results/ ledgers, asserts exact numerical agreement with every "
            "headline claim in the manuscript, exports reproduced CSV tables to reproduced_outputs/tables/ (matching Table 2, Table 3, Table S2, Table S3, "
            "and Table S4), and regenerates all 600-dpi COMMTR figures (Fig1.tif–Fig5.tif, FigS1.tif, and Graphical_Abstract_COMMTR.tif) to "
            "reproduced_outputs/figures/. "
            "Full simulation replication (requires SUMO 1.22.0): run bash scripts/run_full_sumo_pipeline.sh (estimated ~45–90 min on a 16-core CPU "
            "for a single penetration level). For any replication questions, please contact Liang Zheng (zhengliang@csu.edu.cn) or Yifan Zhang (204201048@csu.edu.cn).",
        ),
    ]

    for lbl, txt in sections:
        jc_sec = "left" if "access" in lbl.lower() else "both"
        body.append(make_p([(lbl, True, False), (txt, False, False)], sz_half_pt=20, jc=jc_sec, space_before=60, space_after=100, line=245))

    body.append(sectPr)
    files["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone="yes")
    OUT_ETS_DOCX.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ETS_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for n, data in files.items():
            zout.writestr(n, data)
    print(f"Wrote {OUT_ETS_DOCX} ({OUT_ETS_DOCX.stat().st_size:,} bytes)")


def build_cover_letter() -> None:
    cl_md = """# Cover Letter — Communications in Transportation Research (COMMTR)

**Date:** December 9, 2026

**To:**
Prof. Xiaobo Qu and Prof. Xiaopeng (Shaw) Li
Editors-in-Chief, *Communications in Transportation Research* (COMMTR)

**Subject:** Initial Submission of Research Article — *"Causal-factored latent queue transfer for zero-shot cross-city traffic signal control under sparse connected-vehicle observation"*

Dear Editors-in-Chief Prof. Qu and Prof. Li,

We are pleased to submit our original Research Article entitled **"Causal-factored latent queue transfer for zero-shot cross-city traffic signal control under sparse connected-vehicle observation"** by Yifan Zhang, Haoming Li, Liang Zheng (corresponding author), and Qifan Zhang for consideration for publication in *Communications in Transportation Research* (COMMTR).

### 1. Alignment with COMMTR Scope and Core Contributions

Connected-vehicle (CV) telemetry holds major promise for infrastructure-light urban traffic signal control, yet realistic early-deployment market penetration (e.g., 10% CV) conceals roughly 90% of approaching vehicles and destabilizes both classical pressure rules and cross-city reinforcement learning transfer. Our work directly addresses COMMTR's core themes of connected mobility, intelligent traffic control, and fully reproducible transportation analytics through three contributions:

1. **Deconfounded causal-factored latent lane-state transfer (CFCMT-LQ):** Rather than transferring topology-dependent signal control policies, CFCMT-LQ transfers physically interpretable latent lane states trained on 16 h of passive source simulations across six urban domains (zero counterfactual simulator branching, zero target-city labels). Excluding five raw static road-geometry covariates from nonlinear residual trees prevents domain fingerprinting on unseen short-block corridors, while factoring estimation into three sparse physical mechanisms (halted queues, moving demand, and downstream occupancy; 48 deconfounded features) lowers offline estimation RMSE across all three unseen target cities.
2. **Joint physical sandwich projection and formal guarantees:** We establish conditional joint physical feasibility and error non-expansiveness (Theorem 1), single-step action-margin preservation (Theorem 2), and a practical point-queue Lyapunov drift bound connecting CV estimation error and surrogate-law discrepancy to time-averaged queue length (Theorem 3), with complete proofs provided in the Electronic Supplementary Material (ESM).
3. **Pre-registered multi-city verification across 5,520 SUMO 1.22.0 evaluation cells:** Across Los Angeles, Jinan, and real-world calibrated Salt Lake City corridors, zero-shot CFCMT-LQ with Max-Pressure at 10% CV attains the leading zero-shot three-city waiting time (159.48 s), system vehicle-hours (490.62 veh-h), and lowest observed non-oracle Los Angeles collapse rate (1/20 = 5%, versus 10%–100% for all non-CFCMT-LQ partial-CV comparators). Sequential ablation traces gains from static-geometry deconfounding (-62.85 s, collapses 19/20 to 4/20) and causal parent factoring (-38.44 s, collapses 4/20 to 1/20); on the disjoint 10-seed replication cohort, zero-shot CFCMT-LQ clears 6/8 Holm-adjusted comparisons (p < 0.05), while penetration-matched models lower waiting monotonically from 208.44 s at 5% CV to 103.95 s at 100% CV (within 2.32 s of Oracle-MP).

### 2. Mandatory Ethical, Authorship, AI-Tool, and Format Declarations

- **Originality & Exclusivity:** This manuscript describes original research that has not been published previously in any form or language and is not under consideration by any other journal. All co-authors have approved the final manuscript, author order, and submission to COMMTR.
- **Formatting & Length Compliance:** The manuscript has been strictly prepared in Microsoft Word using the official `COMMTR_Manuscript Template.docx` (10 pages, 6,633 main-body words, 230-word abstract, 8 main display items, Author-Year citations, alphabetized references), accompanied by a mandatory Graphical Abstract (`2656 × 1062 px`), an Electronic Supplementary Material (ESM) PDF (`COMMTR_ESM_CFCMT_LQ.pdf`), and separate 600-dpi TIFF figures. We acknowledge COMMTR's 2026–2027 APC waiver and mandatory overlength page-charge policy (USD 150 per page exceeding 10 pages in the final online version).
- **Data and Code Disclosure Policy Compliance:** In full adherence to COMMTR's *Data and Code Disclosure and Sharing Policy*, we submit our completed official **Replication Package Explanatory File** alongside this manuscript. All source code, 14 SUMO 1.22.0 benchmark scenarios, 33 sealed JSON/Markdown ledgers, 25 unit tests, and one-command verification scripts are openly accessible on GitHub (`https://github.com/erzhu419/CFCMT`, branch `auto/route-a-latent-queue`), and the full archival package (including all 29 `.npz` datasets and 128 `.pkl` trained models) is ready for deposition in **ETS-Data** (`https://ets-data.sciopen.com`) to receive a permanent DOI prior to publication. No proprietary or confidential restrictions apply.
- **Generative AI Disclosure (Section 8 of Instructions for Authors):** During the preparation of this manuscript, AI-assisted writing and formatting tools were used solely for English language polishing, LaTeX-to-Word conversion, and formatting verification. No AI tool was listed as an author, nor used to fabricate, alter, or manipulate any research data, simulation outputs, or empirical findings. All authors thoroughly reviewed and take full responsibility for the final content.
- **Competing Interests:** The authors declare no competing financial or non-financial interests.

### 3. Suggested Potential Reviewers *(Please fill in 4–5 independent experts before submission)*

1. **[TODO: Prof. Name 1]**, [Affiliation], [Email] — Expertise: Connected-vehicle queue estimation and urban traffic signal control.
2. **[TODO: Prof. Name 2]**, [Affiliation], [Email] — Expertise: Max-Pressure control and analytical network traffic stability.
3. **[TODO: Prof. Name 3]**, [Affiliation], [Email] — Expertise: Cross-city reinforcement learning and transfer learning for traffic signal control.
4. **[TODO: Prof. Name 4]**, [Affiliation], [Email] — Expertise: Microscopic traffic simulation and partially observed CAV traffic operations.

Thank you very much for considering our manuscript for publication in *Communications in Transportation Research*. We look forward to the editorial assessment and peer review.

Sincerely,

**Liang Zheng** (Corresponding Author)
Professor, School of Traffic and Transportation Engineering
Central South University, Changsha 410075, China
E-mail: zhengliang@csu.edu.cn

On behalf of all co-authors: Yifan Zhang, Haoming Li, Liang Zheng, and Qifan Zhang.
"""
    OUT_CL_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_CL_MD.write_text(cl_md, encoding="utf-8")

    # Convert Cover Letter cleanly to Word (.docx) using ETS template shell (clean A4 1-inch margins, removing logo)
    with zipfile.ZipFile(ETS_TPL, "r") as zin:
        files = {n: zin.read(n) for n in zin.namelist()}
    doc = etree.fromstring(files["word/document.xml"])
    body = doc.find(f"{W}body")
    sectPr = copy.deepcopy(body.find(f"{W}sectPr"))
    for ch in list(body):
        body.remove(ch)

    import re
    for block in [b.strip() for b in cl_md.split("\n\n") if b.strip()]:
        if block.startswith("# "):
            body.append(make_p([(block[2:].strip(), True, False)], sz_half_pt=26, jc="center", space_before=0, space_after=140, line=240))
        elif block.startswith("### "):
            # Parse possible italic suffix in heading cleanly
            h_txt = block[4:].strip()
            h_runs = []
            pos = 0
            for m in re.finditer(r"(\*[^*]+\*)", h_txt):
                if m.start() > pos:
                    h_runs.append((h_txt[pos:m.start()], True, False))
                h_runs.append((m.group(1)[1:-1], False, True))
                pos = m.end()
            if pos < len(h_txt):
                h_runs.append((h_txt[pos:], True, False))
            body.append(make_p(h_runs, sz_half_pt=21, jc="left", space_before=120, space_after=60, line=240))
        else:
            for line in block.splitlines():
                line = line.strip()
                if not line:
                    continue
                runs = []
                pos = 0
                for m in re.finditer(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", line):
                    if m.start() > pos:
                        runs.append((line[pos:m.start()], False, False))
                    tok = m.group(1)
                    if tok.startswith("**"):
                        runs.append((tok[2:-2], True, False))
                    elif tok.startswith("*"):
                        runs.append((tok[1:-1], False, True))
                    else:
                        runs.append((tok[1:-1], False, False))
                    pos = m.end()
                if pos < len(line):
                    runs.append((line[pos:], False, False))
                is_bullet = line.startswith(("- ", "1. ", "2. ", "3. ", "4. "))
                jc_line = "left" if ("http" in line or len(line) <= 90) else "both"
                body.append(make_p(runs, sz_half_pt=20, jc=jc_line, space_before=15, space_after=65, line=240, left_indent=360 if is_bullet else 0, hanging=220 if is_bullet else 0))

    body.append(sectPr)
    files["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone="yes")
    with zipfile.ZipFile(OUT_CL_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for n, data in files.items():
            zout.writestr(n, data)
    print(f"Wrote {OUT_CL_DOCX} ({OUT_CL_DOCX.stat().st_size:,} bytes) and {OUT_CL_MD}")


if __name__ == "__main__":
    build_ets_explanatory_file()
    build_cover_letter()

# Cover Letter — Communications in Transportation Research (COMMTR)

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
- **Formatting & Length Compliance:** The manuscript has been strictly prepared in Microsoft Word using the official `COMMTR_Manuscript Template.docx` (10 pages, 6,450 main-body words, 230-word abstract, 8 main display items, Author-Year citations, alphabetized references), accompanied by a mandatory Graphical Abstract (`2656 × 1062 px`), an Electronic Supplementary Material (ESM) PDF (`COMMTR_ESM_CFCMT_LQ.pdf`), and separate 600-dpi TIFF figures. We acknowledge COMMTR's 2026–2027 APC waiver and mandatory overlength page-charge policy (USD 150 per page exceeding 10 pages in the final online version).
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

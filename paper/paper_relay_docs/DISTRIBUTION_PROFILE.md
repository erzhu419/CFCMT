# Target Community Distribution Profile (IEEE TVT / IEEE T-ITS / TR-C)

## 1. Anchor Set Summary

- **Personal / Co-Author House-Style Anchor (`--anchor`)**: `paper/Haoming_Li_Version_orig_20261202_backup/main.tex` (Co-author Haoming Li's IEEE TVT two-column `IEEEtran` manuscript, 12 pages, 43 peer-reviewed references, zero arXiv preprints, exact author/affiliation/NSFC+Hunan grant footnotes, clean `booktabs` tables, colorblind-safe vector figures, formal theorems/propositions + Appendix A proofs).
- **Expert & Offline Data Community Anchors (4 Fine-Grained Sub-Categories)**:
  1. *Partial-CV Queue Estimation & V2I Sensing*: Liu et al. (TR-C 2009), Comert & Cetin (EJOR 2009; IEEE T-ITS 2011), Tiaprasert et al. (IEEE T-ITS 2015), Feng et al. (TR-C 2015), Zhao et al. (IEEE T-ITS 2022), Tan et al. (IEEE T-ITS 2025).
  2. *Partial-Observability Signal Control & DRL*: Zhang et al. (IEEE T-ITS 2021), Mo et al. CVLight (TR-C 2022), Chu et al. (IEEE T-ITS 2020), Chen et al. MPLight (AAAI 2020), Zheng et al. FRAP (CIKM 2019).
  3. *Analytical Max-Pressure & Spillback Stabilization*: Varaiya (TR-C 2013), Kouvelas et al. (TRR 2014), Mercader et al. (TR-C 2020), Levin et al. (TR-C 2020), Liu & Gayah (TR-C 2022).
  4. *Cross-City Transfer & Causal Representation Learning*: Zang et al. MetaLight (AAAI 2020), Jiang et al. GESA (IEEE T-ITS 2024), Jiang et al. X-Light (IJCAI 2024), Sun et al. CrossLight (KDD 2024), Da et al. PromptGAT (AAAI 2024), Schölkopf et al. (Proc. IEEE 2021), Feng et al. (NeurIPS 2022).

## 2. Canonical IEEE TVT Community Backbone

- **Format**: `\documentclass[journal]{IEEEtran}`, two-column, non-anonymous, `\usepackage{cite}` + `\bibliographystyle{IEEEtran}` (zero `\citep`/`\citet`), `\begin{IEEEkeywords}...\end{IEEEkeywords}`, ~12–14 pages all-inclusive (references & Appendix A count toward page budget).
- **Section Progression**:
  1. I. Introduction (1.2–1.5p, includes Fig. 1 architectural overview + 3 falsifiable contribution bullets)
  2. II. Related Work (~0.8–1.0p, thematic synthesis across 3–4 sub-categories)
  3. III. Problem Formulation and Partial-CV Observation Model (~1.2p, V2I partial-CV telemetry, 1-Hz shockwave/conservation estimators, and static-geometry domain-shift formulation)
  4. IV. Methodology: Causal-Factored Latent Queue Transfer (`CFCMT-LQ`) (~2.5p: physical anchors, three deconfounded causal mechanism heads $\mathcal{M}_{1a}/\mathcal{M}_{1b}/\mathcal{M}_2$, joint physical sandwich projection, universal analytical Max-Pressure/GP/SAGP coupling, optional Red-Gated Empirical-Bayes adaptation, Algorithm 1, and Theorems 1–3)
  5. V. Experimental Evaluation (~4.0–4.5p: setup & 20-seed pre-registered protocol, offline estimation accuracy, 20-seed closed-loop main benchmark & complete pre-registered statistical inference + untouched replication & exploratory complementary estimands, 3-step near-factorial ablation, 3-draw adaptation robustness, 5-level CV penetration response, and offline simulation budget)
  6. VI. Discussion and Limitations (~0.8p: LA heavy-tailed bistability, zero-shot vs optional few-shot positioning, implementation details & claim boundaries)
  7. VII. Conclusion (~0.3p)
  8. Appendix A: Proofs of Theorems 1–3 (~0.8–1.0p)
  9. References (~1.0p, 100% peer-reviewed verified entries, zero arXiv preprints).

## 3. Common-Support Gap Checklist (Verified Against Sealed Evidence)

- Network & scenario specification table (Table I): **COVERED** (`collect_source_manifest.json`, `collect_target_adapt_manifest.json`, `scenario_registry.py`).
- Mechanism architecture & causal parent table (Table II): **COVERED** (`lane_features.py`: 28/16/15 deconfounded parents vs 48/53 dense).
- Offline lane-level state estimation table across all 3 cities (Table III): **COVERED** (`v3_pilot_dev/offline_model_audit.json`).
- Main 20-seed closed-loop comparison across analytical, RL, ablation, and zero/few-shot controllers (Table IV): **COVERED** (`v3_confirm_virgin_20seed/closed_loop_summary.json`).
- Complete pre-registered statistical inference table (Families 1–3, Sub-Cohorts A/B, exploratory complementary estimands) (Table V): **COVERED** (`v3_confirm_virgin_20seed/closed_loop_summary.json` & `01_handoff.md`).
- Robustness & penetration sensitivity table (Experiments C & D) (Table VI): **COVERED** (`v3_confirm_3draws/` & `v3_confirm_penetration/`).
- Formal theoretical properties with complete proofs (Theorems 1–3): **COVERED** (rigorous proofs verified in Appendix A).
- Compute / simulation budget & operational caveats: **COVERED** (16 passive source hours; two-seed moving OOF proxy; non-incoming downstream exit conversion).

## 4. Out-of-Distribution (OOD) Forbidden Zone (STRICTLY BANNED IN `main.tex`)

- NEVER mention `.py`/`.sh`/`.json`/`.npz`/`.pkl` filenames, Python class/function identifiers (`FactoredLatentQueueEstimator`, `PartialCvObserver`, `run_fit_models`), CLI flags, git commits/branches, or directory paths.
- NEVER use internal project nicknames (`Route-A`, `B1`, `v2`, `v3`, `Stage-0`, `Code Hub`, `Paper Loop`, `batch_003`, `subcohort_a_legacy_10seed`, `virgin seeds` -> use standard academic terms: *"held-out test seeds"*, *"pre-registered confirmation panel"*, *"10-seed benchmark cohort"*, *"10-seed unseen replication cohort"*, *"development validation seeds"*).
- NEVER write defensive audit-report phrasing (`strictly audited`, `honestly disclose to avoid overclaiming`, `we do not claim...` as scattered disclaimers) — use crisp, natural, calibrated IEEE Transactions academic prose.
- NEVER include arXiv preprints in `references.bib` (match Haoming Li's 100% peer-reviewed IEEE TVT reference standard!).

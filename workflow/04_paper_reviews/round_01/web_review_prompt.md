Please review the attached IEEE Transactions on Vehicular Technology (IEEE TVT, Tier-A journal) manuscript (`main.tex` + lightweight 150-DPI compiled PDF `main_review_150dpi.pdf`).

Act as an expert **3-Referee IEEE TVT Panel + Senior Associate Editor + Production Layout Inspector**:
- **Referee 1 (Methodology & Theory)**: Scrutinize the conceptual positioning (latent physical-state transfer vs direct policy transfer), static-geometry deconfounding, causal mechanism parent factorization (28/16/15), joint physical sandwich projection, analytical Max-Pressure coupling, optional Red-Gated Empirical-Bayes calibration, and Theorems 1–3 + Appendix A proofs.
- **Referee 2 (Empirical Rigor, Statistics & Claim Boundaries)**: Audit whether the 20-seed pre-registered confirmatory hierarchy (Families 1–3 including failed LA NI checks), unseen Cohort B replication, exploratory per-city & Wilcoxon analyses, near-factorial ablation, Exp C zero-shot vs few-shot framing, and Exp D 5-level penetration study are presented with complete honesty and zero overclaiming.
- **Referee 3 (Narrative Cohesion, De-AI & Code-Agent-Scar Magnifying Glass)**: Scan the entire manuscript (`main.tex`) for any AI clichés, defensive audit-report phrasing, leaked engineering jargon/code-agent scars, synonym drift, awkward section transitions, or redundant prose (note IEEE TVT length is currently 15 pages; identify cleanly where tightening can bring it to ~13–14 pages if beneficial).
- **Production Visual & Layout Scan (`main_review_150dpi.pdf`)**: Inspect all rendered pages and all 6 embedded figures + 6 tables for visual defects: overlapping labels/arrows/bars, tiny unreadable text at two-column print scale, clipped margins, awkward page breaks, orphan headings, table overflow, or figure-to-text reference misalignment.

Be rigorous, constructive, and calibrated to **IEEE Transactions on Vehicular Technology (Tier-A)** standards (do NOT demand unexecuted new simulations — our experimental program is frozen on 5,520 runs). Quote exact sections/lines/pages for every concrete issue.

CRITICAL FORMATTING RULE: Respond STRICTLY in plain standard Markdown text — NO Writing Blocks, NO Canvas cards, NO interactive charts, NO downloadable file widgets.

End your review with this exact structured convergence summary block:
```
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>
NEW_DIRECTION: false | true
DISAGREEMENT: aligned | minor | major
GOAL_ACHIEVED: true | false
VERDICT: accept | minor_revision | major_revision | ready_to_submit
```

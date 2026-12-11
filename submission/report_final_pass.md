# Report final pass (task 12)

Version 1.0 · 11 Dec 2026 · `report/keepr_report.tex` → `report/keepr_report.pdf`. Rebuild with `cd report && latexmk -pdf keepr_report.tex` (needs TeX Live with IEEEtran, or upload the `report/` folder to Overleaf).

Status key: ✅ checked by Claude (11 Dec, 04:00 PKT) · ⏳ needs a person · ❌ open problem.

## 1. Brief compliance (AI341, Section 5 deliverables)

| # | Deliverable | Where in the report | Status |
|---|---|---|---|
| 1 | Requirements spec, ranked conflicting targets | Sec. IV, Table I (+ `docs/requirements.md`) | ✅ |
| 2 | Data analysis + baseline, in-distribution vs shifted | Sec. V, Table II; Sec. VII-A (Step 1); Table on shifted sets | ✅ baseline (3 seeds) on both shifted sets filled 11 Dec |
| 3 | Ablations (≥ 4, one factor, 3 seeds) + efficiency study | Table "ablations" (4 factors × 3 seeds); Sec. VIII (3 strategies), Pareto figure, INT8 table | ✅ all 4 factors × 3 seeds on val all, val hi, test hi (seeds 0 and 2 rerun 11 Dec, D44) |
| 4 | Robustness, calibration, OOD, failure cases | Sec. IX (stress fig., reliability fig., OOD table, shifted table), Sec. X (shortcut table, Grad-CAM fig., 5 failures) | ✅ |
| 5 | Working prototype | Sec. XI + app figure; repo `app/` | ✅ |
| 6 | Model card + trade-off justification | Appendix A (+ `docs/model_card.md`), Sec. XII | ✅ |
| 7 | Technical report ≤ 12 pages, IEEE format | IEEEtran conference, 11 pages incl. references and appendices | ✅ |
| 8 | Contribution statement | Appendix C | ⏳ each member confirms their line; Rabia's "other contributions" is a red placeholder |

Rules: pretrained models cited with source and licence (Appendix A, Sec. XI) ✅ · shifted sets never used for training/tuning, reported once ✅ · fixed seeds, configs, requirements file (Appendix D) ✅ · free-tier GPU (Kaggle T4) ✅ · AI-use disclosure (Appendix B) ⏳ team must agree the wording.

## 2. Mechanical checks

| Check | Result |
|---|---|
| Page count | 11 of 12 ✅ |
| LaTeX errors / undefined references / undefined citations | 0 / 0 / 0 ✅ |
| Overfull boxes (text running into the margin) | 0 ✅ |
| Every bib entry cited | ✅ (32 entries) |
| Figures: all from files in the repo, readable at print size | ✅ overview (TikZ), journey, Pareto, reliability, stress, Grad-CAM, app |
| Tables numbered and referenced in text | ✅ |
| No private photos (wedding, gallery) anywhere | ✅ only aggregate numbers; Grad-CAM uses public Phototriage images; app figure uses public-domain sample photos |
| Teammate's gallery result (9/30) kept out | ✅ (decision log only, as decided 10 Dec) |
| No "we beat published Phototriage" claim | ✅ stated as context only (different protocol) |
| Red `[...]` placeholders left | ❌ 3: disclosure wording, contribution confirmation, Rabia's other contributions |

## 3. Number trace

Every number in the report carries a grey `[source]` tag pointing to a `results/` file or a decision-log entry. Spot-checked against the files on 11 Dec:

| Claim | Report value | File | Match |
|---|---|---|---|
| Final test hi / val hi / test all | 0.769 / 0.784 / 0.677 | results/robust/robust_heldout/metrics.json | ✅ |
| Final ECE (stress run) / not-sure / acc sure vs not | 0.046 / 34 % / 0.758 vs 0.509 | results/stress/stress_metrics.json | ✅ |
| KD 3 seeds val hi / test hi / val all | 0.774 ± 0.007 / 0.760 ± 0.013 / 0.694 ± 0.006 | results/ablations/summary.csv (from r3a, r3b) | ✅ |
| Baseline 3 seeds | 0.656 ± 0.004 val all, 0.714 ± 0.019 test hi | results/ablations/summary.csv; D27 | ✅ |
| Ablation rows | B2 0.646, 288 0.658, shared 0.662, soft 0.665 (val all); test hi 0.693 / 0.736 / 0.729 / 0.717 | results/ablations/summary.csv | ✅ |
| McNemar val / test | p = 9e-5 / 0.11 | results/significance.json | ✅ |
| Probe table | 0.833 … 0.654 | D25 (results/probe/summary.csv) | ✅ |
| Pareto: final 5.3 M, 47 ms | | results/pareto/pareto_table.csv | ✅ |
| INT8 table | 0.741 / 0.752 / 0.714 / 0.624 / 0.452 | D12 | ✅ |
| Real blur 0.997, damaged copies 0.95 | | results/bursts_check/blur_final.json, barat_synth_robust_heldout.json | ✅ |
| Shortcut table | | results/explain/shortcut.json (D40) | ✅ |
| Stress drops at level 2 (16 / 6 / 2 / 10 pts) and OOD "Not sure" rates | 0.609 / 0.706 / 0.751 / 0.671 | results/stress/stress_curves.csv, stress_metrics.json | ✅ |
| Baseline on shifted sets | 0.978 ± 0.002 blur; 0.85 ± 0.02 damaged | results/bursts_check/blur_baseline_*.json, barat_synth_baseline_*.json | ✅ |
| 289 vs 290 high-agreement test pairs | both, explained in Sec. III | protocol (≥/>) vs strict inequality in stress/shortcut scripts | ✅ fixed 11 Dec |
| Smile 0.827 vs 0.831, eyes 0.589 vs 0.724 | | D37 round 2 (results/face_state/) | ✅ |

## 3b. Story flow (full read-through, 11 Dec)

Read end to end: abstract → intro "story in brief" → related work → protocol → requirements → data → method → journey Steps 1–6 (each step: what we tried, why, what happened, what it led to) → efficiency → robustness → explainability → prototype → discussion/threats → conclusion. Each Step ends with the reason for the next one; the Fig. 2 journey plot matches the Step order and dates. Numbers in the abstract, Table IV, Sec. IX and Appendix A agree (0.769 test hi is the training evaluator with flip TTA; 0.768 in Sec. IX/Table X is the stress script without TTA, both stated). Figures checked at print size: Pareto axis labels are small but legible; all others clear. ✅

## 4. For a person to do before submitting

1. ✅ Baseline shifted numbers filled (11 Dec).
2. ⏳ All three members read the AI-use disclosure (Appendix B) and the contribution statement (Appendix C) and agree; then delete the red notes.
3. ⏳ Team review for checkpoint feedback (Fri 11 Dec): mark anything unclear; Claude applies fixes.
4. ⏳ Optional: switch to A4 (`\documentclass[conference,a4paper]{IEEEtran}`) if the department prints on A4; re-check the page count.
5. ⏳ Final build and a last read-through of the PDF on paper or a big screen.

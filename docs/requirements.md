# Keepr requirements spec

Version 1.0 · 6 Dec 2026 · tracker task #2 · decisions.md D29

Keepr picks the best photo in a burst or near-duplicate series. It runs in the browser, and it says
"Not sure" instead of guessing when the call is close. This page lists who the system is for, what
each of them needs, the targets those needs turn into (ranked), and how the AI341 metrics (macro
recall and macro F1) map onto our pairwise task.

## 1. Stakeholders

| # | Stakeholder | What they need | Main risk if we fail |
|---|---|---|---|
| S1 | **Event and wedding photographer** (primary user). Shoots thousands of frames, culls each series down to one or two keepers. | Correct picks on clear-cut series. Never silently drop the only good frame (eyes open, sharp). Fast enough to cull a whole shoot. Control over close calls. | Wrong pick means a lost keeper, or they stop trusting the tool and cull by hand again. |
| S2 | **Casual phone user** (secondary user). Has bursts and near-duplicates clogging the camera roll. | One tap to keep the best and clear the rest. Works on a laptop or phone without installing anything or uploading private photos. | Photos leave the device; the tool is too slow or too big to load. |
| S3 | **People in the photos** (affected, not users). | Their images are not uploaded, stored or used for training without consent. | Privacy breach, especially for wedding guests (task #6 data). |
| S4 | **AI341 course staff and viva examiners**. | A sound, measured and reproducible deep-learning system: stated targets, ablations, calibration, robustness, honest failures, training on free-tier GPUs. | Marks lost for unmeasured or unreproducible claims. |
| S5 | **Research readers** (paper reviewers, ICIP / CVPR workshop). | Fair comparison with published Phototriage results, and a clear contribution (distilled, calibrated, on-device). | Over-claiming against numbers measured on a different test protocol. |
| S6 | **Team (maintainers)**. | One-command eval, pinned environment, every number traced to `results/`. | Numbers can't be regenerated for the report or viva. |

## 2. Ranked targets

Ranked by how much the stakeholders lose if the target is missed. The status column uses the locked
final model (EffB0 two-teacher feature KD, seed 0, 5.3 M params; decisions.md D25) and the 3-seed
mean where we have it.

| Rank | Requirement (stakeholder) | Metric | Target | Status (6 Dec) |
|---|---|---|---|---|
| R1 | Pick the human-preferred photo on clear-cut pairs (S1, S2, S5) | Accuracy on Phototriage **high-agreement** test pairs (≥70 % of voters agree) | ≥ 0.75, 3-seed mean | **Met**: 0.760 ± 0.013 (3 seeds); locked seed 0 = 0.745 |
| R2 | Fair on both sides of the pair (S4), see §3 | **Macro F1** and **macro recall** over {A better, B better}, high-agreement test | ≥ 0.75, and within 0.01 of accuracy | Locked seed 0: macro F1 0.745, macro recall 0.745, accuracy 0.745. The gap is 0.000, so there is no side bias. |
| R3 | Privacy: photos never leave the device (S2, S3) | Architecture check: inference runs only in the browser (ONNX Runtime Web), with no upload endpoint | 0 photos uploaded | **Met** by design (Next.js static app, ONNX in wasm) |
| R4 | Know when it doesn't know (S1) | ECE (15 bins) on test, plus accuracy at 80 % coverage (abstain on the least confident 20 %) | ECE ≤ 0.08; acc@80 ≥ accuracy@100 + 3 pts | ECE 0.067. All-pairs acc 0.644 → 0.698 at 80 % coverage (+5.4 pts). **Met** |
| R5 | Small and fast on a normal laptop or phone (S2, S4) | Parameters, model file size, browser latency per photo | < 10 M params; ≤ 10 MB INT8; ≤ 100 ms per photo (laptop, wasm) | 5.3 M params. The INT8 size and latency for this model come from the ONNX export (keepr-onnx-export notes: 4.3 MB, 63 ms per photo on the earlier student). Re-measure for the locked model in task #9. |
| R6 | Distillation pays off (S5, hypothesis H1) | Student accuracy ÷ CLIP ViT-B/16 teacher-head accuracy on high-agreement test | ≥ 0.95 with ≥ 8× fewer params | 0.760 / 0.806 = **0.94** (miss by 1 pt). We report it as a near miss. |
| R7 | Holds up on real shoots, not just Phototriage (S1) | Accuracy on our wedding shifted set, scored once (task #6) | ≥ 0.70 high-agreement; report missed good photos (Think-about-it idea 3) | Pending (task #6) |
| R8 | Robust to common capture problems (S1, S4) | Accuracy versus blur, low light, JPEG and occlusion strength; how often "Not sure" fires on OOD input | No more than 10 pts drop at moderate strength | Pending (task #5) |
| R9 | Reproducible (S4, S6) | Fresh clone + pinned requirements → eval of the locked checkpoint gives the same numbers | All reported metrics within ±0.005 | Pending: task #3 Kaggle run (`notebooks/runs/repro`) |
| R10 | Trainable on free compute (S4) | GPU-hours per full training run on Kaggle T4 | ≤ 1 Kaggle session (12 h) per seed | **Met**: about 2.5 h per seed (r3b kernel) |

Why this order: R1–R2 are the core job; if the pick is wrong nothing else matters. R3 is a hard
constraint, not a trade-off. R4 is what makes Keepr safe to trust (a confident wrong pick costs a
photographer a keeper; a "Not sure" costs them one glance). R5–R6 are the efficiency story the brief
and the paper are built on. R7–R8 test whether R1 transfers outside the benchmark. R9–R10 are
process requirements.

## 3. Macro recall and macro F1 for a pairwise task

The brief asks for macro recall and macro F1, which are defined for classification. Keepr does not
output one label per image. It outputs P(A is better than B) for a pair. Here is how we translate it.

**Classes.** Each pair is a two-class decision: class 0 = "B is better", class 1 = "A is better". The
prediction is `P(A better) > 0.5`. Macro recall is the mean of the recall on each class; macro F1 is
the mean of the two per-class F1 scores (`keepr.evaluate.macro_f1_recall`, written to every
`metrics.json`).

**What it adds.** Macro metrics guard against a model that leans to one side, for example always
preferring the left image, or the brighter one when brightness happens to correlate with position.
Plain accuracy can hide that when the classes are unbalanced.

**Why it is close to accuracy for us, and why that is a result, not a waste.** Pair order (A vs B) is
arbitrary, so the classes are nearly balanced (test: 48 % class 1; val: 56 %). With balanced classes
and no side bias, macro recall ≈ macro F1 ≈ accuracy. Measured on the locked model:

| Split | n | Accuracy | Macro F1 | Macro recall |
|---|---|---|---|---|
| Val, all pairs | 1135 | 0.700 | 0.697 | 0.699 |
| Val, high agreement | 642 | 0.779 | 0.777 | 0.779 |
| Test, all pairs | 483 | 0.644 | 0.644 | 0.645 |
| Test, high agreement | 290 | 0.745 | 0.745 | 0.745 |

Gaps of at most 0.003 show the student has no position bias. That matters because our VLM teacher
**did** have one (keepr-sat5-plan: the Qwen teacher preferred one position), and order debiasing was a
design step. So we report macro F1 and macro recall as a bias check alongside accuracy, not as the
headline number.

**Why the headline stays high-agreement accuracy.** On low-agreement pairs (e.g. 55/45 votes)
there is no right answer to recall, so they add label noise to every metric. Phototriage papers
report accuracy, so accuracy keeps us comparable (with the caveat in R1: published 73–75 % numbers are
all-pairs, so we do not claim to beat them).

**The "Not sure" outcome.** The app abstains when the calibrated confidence is below a threshold
(`NOT_SURE_BELOW = 0.6`, provisional). This makes the decision three-way at use time, so we report
abstention separately as coverage versus accuracy instead of folding it into macro F1. On test, all
pairs: at confidence ≥ 0.60 the model answers 61 % of pairs at 0.757 accuracy; at ≥ 0.70 it answers
34 % at 0.840. The final threshold is chosen on val (task #5), never on test.

## 4. Out of scope

Aesthetic scoring of single photos, editing or enhancement, cloud sync, and event grouping
(optional add-on, task #15, only after the report is locked).

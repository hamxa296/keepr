# Keepr viva pack

Version 1.0 · 11 Dec 2026 · tracker task 13. For each member: read Part A (walkthrough) until you can tell it without notes, learn Part B (numbers), then practise Part C (mock questions) in pairs: one asks, one answers, swap. The brief says every member must be able to explain and defend **any** part, so don't split by owner.

Sources: report `report/keepr_report.pdf`, decision log `docs/decisions.md` (Dn), requirements `docs/requirements.md`, model card `docs/model_card.md`.

---

## Part A · Walkthrough (about 10 minutes if told end to end)

### A1. The problem (1 min)
- **Who:** a photo studio / wedding photographer (primary), a phone user (secondary). People in photos are affected stakeholders (privacy).
- **Decision:** in each burst of near-identical photos, which one do we keep?
- **Why it fits the brief:** real photos differ from the benchmark (shift), a wrong confident pick loses a keeper (cost of error), it must run in a browser (compute limit), and the user must know when it's guessing (trust).
- **Framing:** pairwise preference. A network gives each photo a score s(x); P(A beats B) = sigmoid(s(A) − s(B)). This is the **Bradley-Terry** model. One forward pass per photo, so a burst of n photos costs n passes, not n(n−1)/2.

### A2. Data (2 min)
- **Phototriage** (Chang et al. 2016): 15,543 photos in 5,953 series, crowd votes per pair, stored as a preference ratio v in [0, 1].
- **Official test labels were never released**, so: official *val* (195 series, 483 pairs) = our **test**; 10 % of official train series = our **val** (1,135 pairs); the rest = train (10,940 pairs). (D6)
- **Leakage:** split by *series*, never by photo (photos in a series are near-duplicates). Four byte-identical duplicate groups found; one spans two series (1204/1205) so they go in the same split.
- **Format cue removed:** 71 % of the ".JPG" files are really PNGs; we re-encode all as JPEG so the file format can't leak information.
- **Imbalance:** the A/B label is balanced (pair order is random: 48 % / 56 %). The real imbalance is *agreement*: 43 % of val pairs are near 50/50 votes. So the headline metric is **high-agreement accuracy** (v > 0.7 or < 0.3), the official Phototriage protocol: 290 test pairs, 642 val pairs.

### A3. Baseline (1 min)
- EfficientNet-B0, ImageNet init, Siamese (shared weights), BCE on the majority label, AdamW lr 1e-4, batch 32, fp16.
- First run (10 epochs) peaked at epoch 1, then overfit (val loss 0.62 → 1.08). Cut to 4 epochs, 3 seeds. (D9, D27)
- **Result:** 0.714 ± 0.019 test hi-agree, val all 0.656. Over-confident: ECE 0.108, T > 1 on every seed.

### A4. What did *not* work (2 min) — say this confidently, it's the story
1. **VLM teacher (Qwen2.5-VL-7B), logit distillation.** Asked about each pair in both orders. It picked the *second* photo 96 % of the time (position bias). Averaging the two orders' log-odds cancels the bias, but the debiased answers were near 50/50. Student: no accuracy gain (0.714), but ECE halved. (D14, D15)
2. **Four single-factor ablations × 3 seeds:** EfficientNet-B2, 288 px, shared crop/flip per pair, soft labels. Val all-pairs (selection metric) stays within ~2 sd of baseline. Only 288 px helps a little, on high-agreement pairs only (+1.9 val hi, +2.2 test hi, low spread), at 1.7x training time and 1.3x latency, about a third of KD's gain, so not adopted. B2 is worse everywhere; shared aug's one-seed 0.738 test settles at 0.729 ± 0.011. Soft labels' only gain is calibration (ECE 0.108 → 0.049). (Ablation table, D16, D23, D44)
3. **Cleaner teacher (frozen CLIP-B/16 head, cross-fitted):** no position bias, better than Qwen on every teacher metric; student still didn't move (0.726). One number per already-labelled pair adds little. (D21)

### A5. The insight and the fix: feature distillation (2 min)
- A **frozen** CLIP-B/16 + small head scored 0.806, above every trained student. So the gap is **pre-training**, not the recipe. (D13)
- **Teacher probe:** frozen features of 10 backbones + BT heads. Best: CLIP-L/14 + SigLIP2-SO400M (0.833 val hi). DINOv2 *hurts* (self-supervised features capture content, not preference). Generic aesthetic predictor is poor (0.654). (D25)
- **Two-teacher feature KD (UNIC-style):** per-teacher projector g_k maps the student feature into each teacher's space; teacher features standardised; loss = (1 − cosine) + SmoothL1; teacher dropping p = 0.25. Stage 1: 15 epochs KD only on unlabelled train photos. Stage 2: pair loss + λ·KD, λ = 1.
- **Result (3 seeds):** val hi 0.774 ± 0.007, test hi 0.760 ± 0.013, val all 0.694. +6.2 / +4.6 / +3.8 points. Same 5.3 M model, same browser cost. McNemar on val, seed 0: p = 9e-5.
- **Why features beat verdicts:** an embedding gives hundreds of numbers per photo, on every photo (no labels needed); a verdict gives one number per pair on pairs that already have a human label.

### A6. Real bursts and the robustness fine-tune (1.5 min)
- On real wedding bursts the model was at chance. Diagnosis: *every* scorer was at chance, including the 0.83 teacher and random; 87 % of hand-labelled within-burst pairs were ties. The test measured taste, not the model. (D31)
- So we built a test that **can** fail: a photo vs a damaged copy of itself (known answer). It found real blind spots: over-exposure 0.53, noise 0.52.
- **Fix:** fine-tune on Phototriage pairs + synthetic "clean beats damaged" pairs (RankIQA idea), BN frozen, L2-SP anchor, lr 2e-5. Held-out variant leaves noise and JPEG *out* of training. **Selection rule fixed in advance:** val all-pairs within 1 point of start, best clean-over-damaged on val photos.
- **Final model:** val hi 0.784, test hi 0.769, damaged-copy mean 0.81 → 0.95 (noise 0.52 → 0.97 although never trained on). Regression: JPEG q10 0.79 → 0.68.

### A7. Efficiency (1 min)
Three strategies: (1) distillation (≈730 M teachers → 5.3 M); (2) INT8 post-training quantisation: weights-only = 4.3 MB, no accuracy loss; static/dynamic activation INT8 loses 3–29 points (EfficientNet's depthwise convs + SiLU) and isn't faster in the browser anyway; (3) backbone search (B0 vs B2, TinyCLIP, MobileCLIP2, ensembles). **Pareto:** under 10 M the final model dominates everything; going up the frontier costs 2–16× size for 1.4–3.7 points.

### A8. Trust: calibration, rejection, robustness, OOD, explainability (1.5 min)
- Temperature scaling on val (1 parameter, doesn't change ranking). ECE 0.046 (target ≤ 0.08).
- "Not sure" below 0.6 confidence: fires on 34 % of pairs; accuracy 0.758 when it answers vs 0.509 when it abstains → it abstains on coin flips.
- Stress (both photos damaged, level 2): blur −16, low light −6, JPEG −2, occlusion −10 points. Blur/low light raise "Not sure" (model knows); **occlusion doesn't** (calibration gap).
- OOD: noise and text pages 100 % "Not sure"; flat colours/gradients 60 % (40 % slip through → add an input check).
- Grad-CAM + shortcut check: brightness is **not** a shortcut; sharpness is a **partial** one (−16 points when humans prefer the less sharp photo). Five failure types: missed subject, framing cut by centre crop, posed face over candid moment, night scenes, expression/moment.

### A9. The app (1 min)
Next.js static site, ONNX Runtime Web (wasm) + MediaPipe, nothing uploaded. Drop a folder → score each photo → group into bursts (0.75·embedding cosine + 0.25·colour layout, average linkage, threshold chosen on Phototriage val series: ARI 0.86) → per burst "Best" or "Not sure" → keep/skip → zip. Faces first: closed eyes / hidden faces, then blurred faces, then smiles, then the scorer. Our own **smile CNN** ships (0.827 vs rule 0.831, AUC 0.91); our eyes head failed (dataset shortcut) so the eye rule stays. /video page picks the best frame of a clip.

---

## Part B · Numbers to know cold

| What | Number |
|---|---|
| Data | 15,543 photos · 5,953 series · train 10,940 pairs · val 1,135 (642 hi) · test 483 (290 hi) |
| Baseline (3 seeds) | test hi 0.714 ± 0.019 · val hi 0.712 · val all 0.656 · ECE 0.108 |
| Two-teacher KD (3 seeds) | test hi 0.760 ± 0.013 · val hi 0.774 ± 0.007 · val all 0.694 |
| Final model (seed 0) | test hi 0.769 · val hi 0.784 · test all 0.677 · macro F1 0.769 |
| Teacher bound (frozen, ~730 M) | val hi 0.833 · test hi 0.827 |
| Frozen CLIP-B/16 head (86 M) | test hi 0.806 → H1 ratio 0.760/0.806 = 0.94 (needed 0.95) |
| Size / speed | 5.3 M params (4.0 M deployed) · 4.3 MB INT8 · 63 ms/photo browser · 47 ms CPU |
| Calibration | ECE 0.046 · T 1.42 · "Not sure" 34 % · 0.758 vs 0.509 |
| Shifted | real blur top-1 0.997 · damaged copies 0.95 (was 0.81) |
| Published Phototriage | Chang 73.2 %, SPS-MVG 74.7 %, 75.4 % — all-pairs, different protocol: **we don't claim to beat them** |
| Compute | Kaggle T4, ≈ 2.5 h per distilled seed |

---

## Part C · Mock questions with model answers

### Problem and requirements
1. **Why pairwise and not a classifier "good/bad photo"?** Phototriage only has relative preferences, and "good" depends on the alternatives in the burst. Pairwise BT also gives a per-photo score, so the app can rank any burst size.
2. **Why is the headline high-agreement accuracy and not all-pairs?** 43 % of pairs are near 50/50 votes: there's no right answer to learn. It's also the official Phototriage protocol, so comparable. We report all-pairs too.
3. **How do macro recall / macro F1 apply to a pairwise task?** Two classes per pair: "A better" / "B better". Macro metrics average over the two. Because order is random the classes are balanced, so macro F1 ≈ accuracy *if there is no side bias*; we use it as a position-bias check (our Qwen teacher had a strong one; the student has none: 0.769 vs 0.769).
4. **You changed the brief's targets. Isn't that convenient?** The brief allows it with justification. 25 M → 10 M is *stricter* (it must run in a browser). Macro recall on "high-cost classes" doesn't exist in pairwise form, so we mapped it as above. We also changed our own checkpoint metric mid-project (D22) and report both the old and new metric.
5. **Which target did you miss?** R6 (H1, 0.94 vs 0.95) narrowly; R8 partly (blur drops 16 points at level 2). Also our eyes-open CNN failed.

### Data
6. **How did you avoid leakage?** Split by series; duplicates across series forced into the same split; test never used for selection or temperature; private shifted photos never used for training or selection.
7. **Why not use Phototriage's official test split?** Its labels were never released (scoring was by a server that we couldn't use). Official val is what papers report on, so it's our test.
8. **What did the data analysis find that changed your pipeline?** PNG-in-JPG (re-encoded), duplicate across series (split constraint), large aspect-ratio range (centre-crop cuts framing: later failure type 2), agreement imbalance (headline metric choice).

### Baseline and ablations
9. **Why EfficientNet-B0?** Strong accuracy per parameter, ONNX-exportable, ~5 M params, fits the browser budget. B2 was tested as an ablation and was worse.
10. **Why only 4 epochs?** 10-epoch run peaked at epoch 1, then overfit (val loss doubled). Fewer epochs = same best checkpoint, less GPU.
11. **Why no colour jitter or blur augmentation?** Those change exactly the quality cues the model judges (exposure, sharpness); it would teach the model to ignore them.
12. **Your ablations show almost nothing works. Isn't that a failed experiment?** It's a result (288 px gives a small high-agreement gain but doesn't move the selection metric and costs 1.3x latency): with an ImageNet CNN the recipe isn't the bottleneck; it pointed us to pre-training. The brief rewards explaining with data, not only hitting targets.
13. **Why do Qurat's seeds 0 and 2 only report val all-pairs?** Only training logs were committed for those seeds; val all-pairs is the selection metric and is in the log. Test column uses seeds with prediction files.
14. **Why do soft labels improve calibration but not accuracy?** The target becomes the vote fraction, so the model is trained to be 60 % sure on a 3–2 vote instead of 100 %. Ranking (accuracy) barely changes, confidence does.

### Distillation
15. **What is knowledge distillation?** Training a small student to imitate a larger teacher's outputs or internal features, so it inherits what the teacher learned.
16. **Why did the Qwen teacher fail?** Position bias (picked the 2nd photo 96 % of the time). After debiasing, its answers were near 50/50, so little signal; and it was barely better than the student on clear pairs (0.75 vs ~0.72).
17. **How did you debias it?** Ask both orders, average the log-odds; the bias is a near-constant shift in log-odds, so it cancels.
18. **Why does feature KD work when logit KD didn't?** Features carry hundreds of numbers per photo and are available for every photo without labels; a verdict is one number per pair, on pairs that already have a human label.
19. **Why two teachers? Why not DINOv2?** The probe: CLIP-L + SigLIP2 0.833 > SigLIP2 0.828 > CLIP-L 0.790. Adding DINOv2 lowered test accuracy by ~0.05, since self-supervised features capture content, not human preference.
20. **What are the projector and teacher dropping for?** The student's 1280-d feature must be mapped into each teacher's space (different sizes); a small MLP per teacher does that. Teacher dropping (UNIC) stops one teacher dominating and regularises.
21. **Is the gain significant?** Val, same seed: McNemar p = 9e-5, CI +3.6 to +10.8 points. Test (290 pairs) single seed: p = 0.11, so we rely on 3-seed means and val. Every KD seed beats every baseline seed on val hi.
22. **Why not just ship MobileCLIP2-S0 + KD (0.791 val hi)?** 11.4 M (over our 10 M budget), 2.8× latency, one seed, and +1.7 points was below our pre-set bar of +2 points for doubling parameters.

### Robustness, calibration, OOD
23. **What is ECE and how do you compute it?** Expected calibration error: bin predictions by confidence, average |accuracy − confidence| weighted by bin size. We use confidence max(p, 1−p) in 15 bins over [0.5, 1], so it doesn't depend on which photo is "A".
24. **Why temperature scaling?** One parameter, fitted on val by NLL, can't change the ranking, so accuracy is unchanged. Platt/isotonic have more parameters and can reorder.
25. **How did you choose the 0.6 "Not sure" threshold?** On val, as the app rule. On test it abstains on 34 %; accuracy on the abstained pairs is 0.509, i.e. exactly the coin flips.
26. **What's the occlusion "calibration gap"?** Under occlusion accuracy drops to near chance but the model doesn't become less confident, so "Not sure" doesn't fire. Fix: train with occlusion, or a separate occlusion detector.
27. **What OOD inputs did you test?** Noise, text pages, flat colours, gradients, very dark and heavily blurred pairs. Noise/text: 100 % "Not sure"; flat colours/gradients only 60 %.
28. **What are your shifted test sets and why those?** Public real-blur set (real phone/camera optics) and damaged copies of real event photos (known answer). Real bursts turned out to be near-ties with no single right answer, so they can't measure the model.
29. **Isn't the damaged-copy test too easy / synthetic?** The damage is synthetic but the photos are real and outside Phototriage; and the held-out variant never saw noise or JPEG yet improved on them, so it isn't memorising the generator. Real blur is covered by the public set.
30. **Why did JPEG q10 get worse after the fine-tune?** That damage type was held out of training, and the fine-tune spread scores on the trained types; extreme JPEG is rarer in practice than messenger-level compression (q50 is fine: 0.751 in the stress test).

### Explainability and failures
31. **How does Grad-CAM work here?** Gradient of the per-photo score with respect to the last conv feature map, averaged per channel as weights, weighted sum of channels, ReLU → heatmap of where evidence for a high score is.
32. **How did you check for shortcut learning?** For brightness, contrast, sharpness, saturation: does "pick the one with more" predict humans; does the model follow it; and how accurate is the model when humans go against the cue. Plus a logistic fit of the model's choice on [human label, brighter, sharper]: 0.73 / 0.005 / 0.49.
33. **Give me one failure and its fix.** Missed subject: humans pick the shot showing the bridge, the model rewards open sea; Grad-CAM on the bridge photo is empty. Fix: region-level teacher features or a saliency cue.
34. **Your face CNN got 0.994 and then 0.589. What happened?** Shortcut learning: all closed-eye faces came from CEW, all open-eye faces from CelebA, so the net learned "looks like CEW". The hand-labelled real check set caught it. Round 2 added real faces with confident rule labels; still 0.589. We kept the geometric eye rule and shipped only our smile head.

### Efficiency and deployment
35. **Why weights-only INT8 and not full INT8?** Full INT8 broke EfficientNet (dynamic 0.452, min-max 0.624) because of depthwise convs and SiLU's wide activation ranges, and onnxruntime-web isn't faster with INT8 maths anyway. Weights-only: 3.7× smaller, no accuracy loss.
36. **Was the final INT8 model tested on Phototriage?** Not directly (images aren't on the export machine). The same export path on the baseline showed no loss (0.741 FP32 vs 0.752 INT8); we state this caveat.
37. **What does "dominated" mean on your Pareto plot?** Another design is at least as good on both axes (accuracy and size/latency) and better on one. Under 10 M, every design is dominated by the final model.
38. **How do you know it runs in < 100 ms?** Measured in the app's /speed page on hamza's laptop: 63.2 ms per photo including resize, INT8 weights, wasm multi-threaded.

### Process, ethics, AI use
39. **Is it reproducible?** Fixed seeds, one config per run saved next to results, pinned requirements from the Kaggle environment, and a fresh-clone Kaggle kernel that re-predicts and re-evaluates the locked checkpoint: every metric matched (+0.0000).
40. **Privacy?** Nothing is uploaded; inference is in the browser. Face embeddings stay in memory. Private test photos never left the laptop; only aggregates are in the repo.
41. **What are the ethical risks?** Biased training data (Western consumer photos, CelebA demographics, glasses hurt the eye rule), wrong picks deleting keepers (mitigated: Not sure + no auto-delete), a non-commercial face-ID model.
42. **How did you use AI tools?** State it honestly, consistent with the disclosure in the report appendix: what the assistant did, and what the team did (decisions, runs, labels, checks). Then show you understand it by explaining any piece of code the examiner points to (e.g. `src/keepr/feat_kd.py` loss, `src/keepr/evaluate.py` ECE).
43. **If you had two more weeks?** Hand-label a few hundred real closed-eye faces; occlusion-aware abstention; input check for OOD; more seeds of the final recipe; letterboxed input to fix the framing failure.
44. **What's your single most important result?** Distilling foundation-model *features* into a 5.3 M student is the only change that moved accuracy (+4.6 test, +6.2 val points over 3 seeds), and it runs in the browser at 63 ms.

---

## Part D · Code walk-through drill (be ready to open and explain)

| File | What to explain |
|---|---|
| `src/keepr/make_pairs.py` | series split, high-agreement flag, duplicate handling |
| `src/keepr/train.py` | Siamese batch (A and B concatenated), BCE on s(A) − s(B), best.pt by val |
| `src/keepr/feat_kd.py` | teachers, projectors, standardiser, cosine + SmoothL1, teacher dropping |
| `src/keepr/evaluate.py` | hi-agree accuracy, macro F1, ECE (`ece()`), temperature fit, coverage |
| `scripts/adapt_phototriage.py` | damaged-copy fine-tune loop, L2-SP anchor, selection rule |
| `scripts/stress_test.py`, `scripts/explain.py` | stress levels, OOD pairs, Grad-CAM, shortcut fit |
| `src/keepr/export.py` | ONNX export, INT8 variants |
| `app/lib/review.ts`, `app/lib/bursts.ts` | faces-first ordering, burst clustering |

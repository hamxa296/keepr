# Keepr model card

Version 1.0 · 11 Dec 2026 · tracker task 10 · format after Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019).
The report's Appendix A is a short version of this page. Every number links to its source in `results/` or `docs/decisions.md` (Dn).

## 1. Model details

| | |
|---|---|
| Name | Keepr scorer v1.0, run `20261210_effb0_robust_s0` ("robust_heldout", D31) |
| Task | Score each photo of a burst; P(A better than B) = sigmoid((s_A − s_B) / T), T = 1.383 (fitted on val) |
| Architecture | EfficientNet-B0 (ImageNet init) with a scalar head. 5.3 M parameters with the classifier, 4.0 M deployed |
| Training | (1) Feature distillation from frozen CLIP ViT-L/14 + SigLIP2-SO400M, 15 epochs on unlabelled train photos; (2) Siamese Bradley-Terry pairs + distillation, 4 epochs; (3) damaged-copy fine-tune, 250 steps, BatchNorm frozen, L2-SP. Details: report Sec. V, D25, D31 |
| Shipped file | ONNX, INT8 weights / FP32 maths, 4.3 MB (`app/public/models/`, git-ignored; checkpoint in the private Kaggle dataset `hamxa296/keepr-final-robust`) |
| Runtime | ONNX Runtime Web (wasm) in the browser. 63.2 ms per photo on a laptop including resize (D12); 47 ms FP32 PyTorch CPU (D32) |
| Companion models | Our smile classifier (MobileNetV3-Small, 1.52 M, FP32 ONNX 6.1 MB, D37). Fixed pretrained parts: BlazeFace and FaceLandmarker (MediaPipe, Apache-2.0) and MobileFaceNet `w600k_mbf` (InsightFace, non-commercial research licence) |
| Authors | Hamza Arif, Qurat Ulain Ahmed, Rabia Yasin (GIKI, AI341, Fall 2026) |
| Licence | Code: repository licence. The app bundles a non-commercial face-ID model, so the app as a whole is a research prototype |

## 2. Intended use

- **Primary use:** suggest the keeper in a burst or near-duplicate series (event photographers, phone users), with a person making the final call.
- **How it should be used:** look at "Best" picks; review "Not sure" bursts yourself (both top photos are kept); never auto-delete.
- **Out of scope:** scoring the aesthetic value of unrelated photos; judging people's appearance; any decision about a person; automatic deletion without review; use as a face-recognition system.

## 3. Factors

- **Capture conditions:** blur, low light, compression, occlusion and exposure change accuracy (Sec. 6).
- **Content:** night scenes, landmarks/subjects at the edge of the frame, candid vs posed moments (failure types, D40).
- **People:** face checks depend on face size (faces under ~40 px are not judged) and eyewear; we did not measure them by skin tone, age or gender (see Ethics).
- **Burst type:** bursts of near-equal good shots have no single right answer; the model is designed to say "Not sure" there.

## 4. Metrics

High-agreement pair accuracy (Phototriage protocol, raters > 70 % agreed) is the headline. We also report all-pairs accuracy, macro F1 / macro recall over the two pair classes (a side-bias check), ECE (15 bins on confidence max(p, 1−p)), accuracy at 80 % coverage, and the "Not sure" rate. Why each one: `docs/requirements.md` §3.

## 5. Evaluation data

- **In-distribution:** Phototriage official *val* split used as our test set (195 series, 483 pairs, 290 high-agreement), never used for selection. Validation = 10 % of official train series (456 series, 1,135 pairs).
- **Shifted (scored once, never tuned on):** (a) Kaggle "Blur dataset" (kwentar): 350 scenes shot sharp / defocused / motion-blurred on real phones (264) and cameras (86). (b) Damaged-copy test: 120 held-out real event photos, each against a damaged copy of itself (7 damage types). These photos are private; only aggregate scores are recorded.

## 6. Quantitative results (final model)

| Measure | Value | Source |
|---|---|---|
| Test high-agreement accuracy | 0.769 (3-seed distilled student it starts from: 0.760 ± 0.013) | results/robust/robust_heldout/metrics.json; D25 |
| Test all-pairs accuracy | 0.677 | same |
| Val high-agreement / all pairs | 0.784 / 0.700 | same |
| Macro F1 / macro recall (test hi) | 0.769 / 0.770 | same |
| ECE | 0.046 (stress re-run, T = 1.42) / 0.067 (training-run evaluator, flip TTA) | results/stress/stress_metrics.json; metrics.json |
| "Not sure" rate (conf < 0.6) | 34 % of test pairs; accuracy 0.758 when it answers vs 0.509 when it abstains | D39 |
| Accuracy at 80 % coverage (all pairs) | 0.731 vs 0.677 at 100 % | metrics.json |
| Real-blur bursts top-1 | 0.997 ("Not sure" 0.6 %) | results/bursts_check/blur_final.json |
| Damaged-copy test mean | 0.95 (over-exposed 1.00, noise 0.97, JPEG q10 0.68) | results/bursts_check/barat_synth_robust_heldout.json |
| Stress, both photos damaged, level 2 | blur 0.609, low light 0.706, JPEG 0.751, occlusion 0.671 (clean 0.768) | results/stress/stress_curves.csv |
| OOD "Not sure" | noise 100 %, text 100 %, very dark 84 %, heavy blur 70 %, flat colour 60 %, gradients 60 % | D39 |
| Size / speed | 4.3 MB INT8; 63.2 ms/photo in a laptop browser | D12 |
| Smile model, 194 hand-labelled faces | balanced acc 0.827 (rule 0.831), AUC 0.91 | D37 |

## 7. Training data

Phototriage (Chang et al., SIGGRAPH 2016) train split: 4,104 series, 10,940 pairs, crowd preference ratios, used under its research terms; we do not redistribute images or derived labels. Distillation targets come from frozen CLIP ViT-L/14 (OpenAI, MIT licence) and SigLIP2-SO400M (Google, Apache-2.0). Synthetic damaged copies are made from train photos only. Smile model: CEW (closed eyes), CelebA (research-only licence) and 1,939 pseudo-labelled Phototriage train faces.

## 8. Ethical considerations

- **Privacy.** All inference runs in the browser; no photo is uploaded. Face embeddings (biometric data) stay in memory and are never stored or sent. Our private test photos never left the owner's laptop and are not in the repo, on Kaggle or in the report.
- **Bias.** Phototriage is mostly Western consumer photos judged by crowd workers; professional or cultural taste may differ. CelebA is demographically skewed, and we did not audit face-check accuracy across skin tone, age or gender. The eyes-open rule is weaker with glasses (88 % vs 94 % "open" on CelebA, D20).
- **Harm from errors.** A confident wrong pick could make a user delete a keeper. Mitigation: "Not sure" on close calls (both kept), nothing deleted by the app, faces-first ordering so a blink does not win (D33).
- **Licences.** The face-ID model is non-commercial; replace it before any commercial use.

## 9. Caveats and recommendations

- One seed for the final model; test sets of 290 pairs have a standard error of about 2.6 points.
- Known failures: missed subject, framing cut by the centre crop, posed face over a candid moment, night scenes, expression/moment (D40). Sharpness is a partial shortcut; brightness is not.
- Occlusion lowers accuracy without raising "Not sure" (calibration gap). Flat-colour inputs get through 40 % of the time; add an input check before ranking.
- The INT8 file of the final model was not re-scored on test (the images are not on the export machine); the same export path showed no loss on the baseline (D12).
- Our own eyes-open and covered heads do not transfer to real photos (dataset shortcut); the app uses the eye-aspect-ratio rule for eyes.

# Keepr feasibility memo (draft for the supervisor)

Version 1.2 · 5 Dec 2026 · Team Keepr (AI341) · Draft by hamza; numbers from `docs/planning/feasibility_checklist.md` (Scorecard v2.5)

_1.2: distillation 3-seed result filled in (D14). 1.1: 3-seed plots, abstain gain, exact teacher numbers._

## Recommendation

**GO on the Phototriage plan, with one named risk.** Three of the four gating checks pass. The fourth, student accuracy, sits in the grey zone between "go" (≥ 0.68) and "switch" (≤ 0.62). We keep the switch-to-simpler-culler fallback open until the 12 Dec checkpoint (student val high-agreement ≥ 0.75; changed from val ≥ 0.70 on all pairs, see D22).

## What we built in feasibility week

- A Siamese Bradley-Terry scorer: EfficientNet-B0 (under 10M parameters) gives each photo a score, and P(A beats B) = σ(s_A − s_B). Trained on Phototriage (10,940 train pairs; the standard val split is our test).
- Calibration: temperature scaling fitted on val, and abstention on toss-ups (risk–coverage).
- A browser app (Next.js, onnxruntime-web, MediaPipe faces) running the real model, INT8 weights-only, 4.3 MB, with no accuracy loss.
- Reference teachers: a CLIP ViT-B/16 head on frozen features, and a Qwen2.5-VL-7B judge asked about every train pair in both orders.

## Scorecard

| Check | Go if | Result | Verdict |
|---|---|---|---|
| Data access | Phototriage by Sat | On Kaggle 28 Nov | Pass |
| Student val pair accuracy | ≥ 0.68 | 0.663 (test high-agreement 0.730 ± 0.018) | Grey zone |
| Stable over 3 seeds | std ≤ 0.02 | 0.009 val, 0.018 test | Pass |
| Browser speed | < 100 ms/photo | 63.2 ms | Pass |
| Trust | ECE > 0.05 or abstain gain ≥ 3 pts | ECE 0.117 → 0.061 after T; abstain on 20%: +2.4 pts | Pass (on ECE) |
| Student ÷ CLIP | ≥ 0.95 | 0.99 val, 0.91 test | H1 missed on test |
| VLM teacher (bonus) | ≥ 60% on order-consistent pairs | 0.892, but only 7.3% of pairs are order-consistent | Weak |

Plots (3 seeds, test): [reliability before/after T](../results/figures/scorecard_reliability.png): over-confident before, on the diagonal after; [risk–coverage](../results/figures/scorecard_risk_coverage.png): accuracy rises from 0.647 to 0.672 when the model skips its least sure 20%.

## Teacher and distillation

The roadmap's method distils a large judge into the small student. The Qwen2.5-VL-7B judge labelled all 10,940 train pairs in both orders (≈5.4 GPU-hours). Its verdict flips with the order on 93% of pairs: only **7.3%** are order-consistent, and it picks the photo shown **second 96%** of the time (D15). Averaging the two orders' log-odds cancels that shift, but leaves weak, near-50/50 targets.

| Run (EfficientNet-B0, 4 epochs, distilled with λ = 0.5) | val acc | test hi-agree | ECE raw → after T |
|---|---|---|---|
| Baseline, 3 seeds | 0.663 ± 0.009 | 0.730 ± 0.018 | 0.117 → 0.061 |
| Distilled, 3 seeds | 0.660 ± 0.008 | 0.714 ± 0.031 | 0.057 → 0.046 |

**Verdict: no accuracy gain, calibration error halved.** The test gap (−0.016) is well inside seed noise (±0.03 on 290 pairs), so it is neither a gain nor a loss. Raw ECE drops from 0.117 to 0.057 and the fitted temperature from about 2 to about 1.1, so the distilled student comes out of training nearly calibrated. We keep the VLM teacher in the paper as a calibration regulariser and an honest negative result for accuracy. Next teacher: the CLIP head (0.806 test), cross-fitted by series so it never scores pairs it trained on.

## Risks and what we do about them

1. **Accuracy is short of target (val high-agreement 0.70–0.75 vs 0.75 by 12 Dec; target changed in D22 because even CLIP only reaches 0.670 on all val pairs).** Planned fixes, in order: the same crop and flip for both photos of a pair, soft labels (vote fractions), gentler fine-tuning (val loss rises after epoch 1, so the model overfits), then a larger input size.
2. **The VLM teacher is position-biased.** It picks the photo shown second 96% of the time. Averaging both orders removes the bias, but little signal is left, and distillation gives no accuracy gain over 3 seeds (calibration did improve, ECE 0.117 → 0.057). Next we try the CLIP head (0.806) as the teacher instead.
3. **H1 (≥ 95% of CLIP) is missed on test (0.91).** If the fixes above don't close the gap, we narrow the claim to "within 10% of CLIP at 8× fewer parameters, calibrated, in the browser".

## Fallback

If val is still ≤ 0.62 after tuning, we switch to the simpler culler: face-state heads (eyes, smile, sharpness) plus an image-quality head. It uses the same app and the same team, and nothing built so far is wasted.

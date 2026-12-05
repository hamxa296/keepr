# Keepr feasibility memo (draft for the supervisor)

Version 1.0 · 5 Dec 2026 · Team Keepr (AI341) · Draft by hamza; numbers from `docs/planning/feasibility_checklist.md` (Scorecard)

## Recommendation

**GO on the Phototriage plan, with one named risk.** Three of the four gating checks pass. The fourth, student accuracy, sits in the grey zone between "go" (≥ 0.68) and "switch" (≤ 0.62). We keep the switch-to-simpler-culler fallback open until the 12 Dec checkpoint (student val ≥ 0.70).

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
| Trust | ECE > 0.05 or abstain gain ≥ 3 pts | ECE 0.117 → 0.061 after T | Pass |
| Student ÷ CLIP | ≥ 0.95 | 0.99 val, 0.91 test | H1 missed on test |
| VLM teacher (bonus) | ≥ 60% on order-consistent pairs | 0.892, but on only 7% of pairs | Weak |

Plots: `results/figures/reliability_s0.png`, `results/figures/risk_coverage_s0.png`.

## Risks and what we do about them

1. **Accuracy is short of target (0.663 vs 0.70 by 12 Dec).** Planned fixes, in order: the same crop and flip for both photos of a pair, soft labels (vote fractions), gentler fine-tuning (val loss rises after epoch 1, so the model overfits), then a larger input size.
2. **The VLM teacher is position-biased.** It picks the photo shown second 96% of the time. Averaging both orders removes the bias, but little signal is left, and distillation has given no accuracy gain so far (calibration did improve, ECE 0.117 → about 0.04). Next we try the CLIP head (0.806) as the teacher instead.
3. **H1 (≥ 95% of CLIP) is missed on test (0.91).** If the fixes above don't close the gap, we narrow the claim to "within 10% of CLIP at 8× fewer parameters, calibrated, in the browser".

## Fallback

If val is still ≤ 0.62 after tuning, we switch to the simpler culler: face-state heads (eyes, smile, sharpness) plus an image-quality head. It uses the same app and the same team, and nothing built so far is wasted.

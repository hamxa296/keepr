# Baseline EfficientNet-B0, seeds 0–2 (29 Nov 2026; seed 0 replaced 5 Dec, D27)

The 3-seed baseline is `20261204_effb0_s0e4` + `20261129_effb0_s1` + `20261129_effb0_s2`, all 4 epochs.
`20261204_effb0_s0e4` keeps the kernel layout: preds and eval files are under `preds/`.

Small per-run files from the Kaggle outputs (`seeds12.zip`), kept in git so everyone can read
the numbers and use the plots in the paper. Summary rows are in `../results_sheet.csv`; the story
and caveats are in `docs/decisions.md` (D9).

Each run folder has:

| File | What it is |
|---|---|
| `config.yaml` | the exact config the run used (all 4 epochs; the old `20261129_effb0_s0` is a 10-epoch run, superseded by `20261204_effb0_s0e4`, D27) |
| `log.csv` | per-epoch train loss, val loss, val accuracy, seconds |
| `metrics.json` | `evaluate.py` output: test metrics raw and after temperature scaling, val metrics, fitted T |
| `reliability.png`, `reliability_scaled.png` | calibration plots before and after temperature scaling |
| `risk_coverage.png` | accuracy vs how many pairs the model is allowed to answer |

| `best.pt` | the trained weights from the best val epoch (16 MB), for the ONNX export (D11) |

Prediction CSVs are not in git; they are in the private Kaggle dataset `hamxa296/keepr-preds`.
The checkpoints are also in `hamxa296/keepr-checkpoints` on Kaggle.

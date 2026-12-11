# Task 4: single-factor ablations (3 seeds each)

One change at a time against the 4-epoch EfficientNet-B0 baseline (D27). Same config, data split, 4 epochs, batch 32, AdamW 1e-4; only the named factor changes. Mean ± sample sd over seeds 0, 1, 2. Built by `scripts/ablation_summary.py` → `summary.csv`. Decision: D44.

| Factor | Val all (select) | Val hi | Test hi | Test ECE (raw) | Verdict |
|---|---|---|---|---|---|
| Baseline EffB0, 224 px, hard labels, independent aug | 0.656 ± 0.004 | 0.712 ± 0.007 | 0.714 ± 0.019 | 0.108 ± 0.057 | reference |
| Backbone: EfficientNet-B2 (7.7M) | 0.646 ± 0.008 | 0.704 ± 0.007 | 0.693 ± 0.016 | 0.102 ± 0.042 | worse (overfits faster) |
| Input size: 288 px | 0.658 ± 0.004 | 0.731 ± 0.002 | 0.736 ± 0.013 | 0.081 ± 0.031 | small gain on hi pairs only; 1.7× train time, 1.3× latency |
| Augmentation: shared crop/flip per pair | 0.662 ± 0.005 | 0.724 ± 0.006 | 0.729 ± 0.011 | 0.130 ± 0.018 | within noise |
| Loss: soft labels (vote fraction) | 0.665 ± 0.003 | 0.725 ± 0.018 | 0.717 ± 0.003 | 0.049 ± 0.011 | no accuracy gain, halves ECE |
| Two-teacher feature KD (D25), for scale | 0.694 ± 0.006 | 0.774 ± 0.006 | 0.760 ± 0.013 | 0.071 ± 0.004 | the change that works |
| Final model (robust_heldout, 1 seed, D31) | – | 0.784 | 0.769 | – | shipped |

Val = 1,135 pairs (642 high-agreement); test = 483 pairs (290 high-agreement).

## Runs used

- Seed 1 of B2 / 288 / shared: `20261205_*_s1` (5 Dec, our Kaggle).
- Seeds 0 and 2: `20261211_*_s0/_s2`, rerun on 11 Dec (kernels `hamxa296/keepr-ablate-rerun-{b2,288,shared}`, launchers in `notebooks/runs/ablate_rerun_*`, code at 27f80a0) because Qurat's 9 Dec runs (`20261209_*`) committed only `log.csv`, without prediction files, so they had no test numbers.
- Cross-check: the reruns reproduce Qurat's best val all-pairs exactly for B2 (0.6396, 0.6432) and 288 px (0.6537, 0.6599). Shared aug differs slightly (hers 0.6529 / 0.6731, ours 0.6608 / 0.6670), so that config is not bit-reproducible across runs; the mean is the same (0.662 vs 0.661).
- Prediction CSVs are git-ignored (`preds/`); `metrics.json` and plots sit at the top of each run folder. Checkpoints stay on the laptop in `kout_ablate_rerun/`.

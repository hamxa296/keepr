# Keepr

Pick the best photo in a series of near-duplicates with a small, calibrated, on-device model
that says "not sure" on the pairs people themselves disagree on.

AI341 Deep Neural Networks semester project (due **13 Dec 2026**, moved from 18 Dec, see [D28](docs/decisions.md)). The work is designed so a
paper can follow (working title: *Know When It's a Toss-Up: Distilling Vision-Language Models
into Calibrated, On-Device Series Photo Selection*), but paper drafting is deferred until after
the course deadline.

The full plan lives in [`docs/planning/`](docs/planning/), as versioned Markdown with PDF
snapshots. Each doc has one latest version that contains everything, so read only these
(older versions are in `docs/planning/archive/`; rules in [`docs/planning/README.md`](docs/planning/README.md)):

- [Research Roadmap](docs/planning/roadmap.md) (v1.3): gap, hypotheses, method, experiments, risks
- [Paper Summaries](docs/planning/paper_summaries.md) (v1.3): 24 papers, what each gives us
- [Feasibility Checklist](docs/planning/feasibility_checklist.md) (v2.5): the 27 Nov to 4 Dec sprint
- [Changelog](docs/planning/CHANGELOG.md)

## Repository layout

```
docs/planning/   versioned plan: roadmap.md, paper_summaries.md, PDF snapshots, CHANGELOG
docs/            file contracts, compute notes, AI341 brief
configs/         one YAML per experiment run
src/keepr/       Python package: data, models, training, evaluation, teacher, export
scripts/         command-line entry points that call src/keepr
notebooks/       exploration and Kaggle reproducibility notebooks
app/             Next.js browser app (onnxruntime-web + MediaPipe)  [owner: C]
data/            local datasets, not committed (see data/README.md)
preds/ feats/ teacher/ models/   run outputs, shared as private Kaggle datasets, not committed
results/         results sheet export, small figures for the report
```

Large files (images, checkpoints, feature caches, ONNX models) are never committed. They live
in private Kaggle datasets shared with the team (Phototriage, `phototriage-256`, and one dataset
per kind of run output), using the same folder names. All GPU work runs on Kaggle; see
[`docs/compute.md`](docs/compute.md).

## Team

| Role | Owns | Compute |
|---|---|---|
| [A] Person A, GPU + training lead | training script, baseline, seeds, ablations, VLM probe, feature cache | Kaggle T4 ×2 (30 h/week) |
| [B] Person B, data + evaluation | Phototriage splits, `pairs.csv`, `eval.py`, calibration, plots, shifted set, ~200-crop face check set | laptop CPU + Kaggle T4 ×2 (30 h/week) |
| [C] Person C, app + deployment | Next.js app, MediaPipe faces, burst grouping, ONNX/INT8 export, browser speed | laptop CPU + Kaggle T4 ×2 (30 h/week) |

## Conventions

- File formats between team members: [`docs/file_contracts.md`](docs/file_contracts.md).
- Run names: `YYYYMMDD_backbone_seed` (for example `20261129_effb0_s0`). Each run gets one
  config in `configs/` and one row in the shared results sheet
  (template: [`results/results_sheet_template.csv`](results/results_sheet_template.csv)).
- Split by **series**, never by photo. Test pairs are those with more than 70% rater agreement.
- The shifted phone-photo set never touches training or tuning. Tune on the Phototriage
  validation split only.
- At least one student training run must reproduce on a free Kaggle T4 (AI341 rule).

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Feasibility decision (Fri 4 Dec 2026)

**Proposed: GO on the Phototriage plan** (to be confirmed by the team). Three of the four gating rows pass; student accuracy is in the grey zone, so the simpler-culler fallback stays open until the 12 Dec checkpoint (student val high-agreement ≥ 0.75; changed from val ≥ 0.70 on all pairs, see D22). Details: [memo](docs/memo_feasibility.md), [scorecard](docs/planning/feasibility_checklist.md#scorecard).

| Check | Go if | Number | Pass? |
|---|---|---|---|
| Data access | Phototriage on disk by Sat 28 Nov | On Kaggle 28 Nov | Pass |
| Small model (val pair accuracy) | ≥ 0.68 | 0.663 (3 seeds) | Grey zone |
| Stable over 3 seeds | std ≤ 0.02 | 0.009 val / 0.018 test | Pass |
| Browser speed (ms per photo) | < 100 ms | 63.2 ms | Pass |
| Trust (ECE before T / abstain gain) | ECE > 0.05 or gain ≥ 3 points | ECE 0.117 | Pass |
| VLM teacher (bonus) | ≥ 60% on order-consistent pairs | 0.892 on 7% of pairs | Pass, weak |

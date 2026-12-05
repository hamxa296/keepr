# Keepr: next steps checklist (from 4 Dec 2026)

Where we are: baseline EffB0 0.730 ± 0.018 test hi-agree (D9). VLM-teacher distillation seed 0 is logged (D14): 0.679 test hi-agree for both variants, with val unchanged and ECE improved. Seed 1 was attempted but ran **without** the teacher (CSV not found), so it counts as a baseline seed-1 rerun. The go/no-go checkpoint is **12 Dec: student val high-agreement ≥ 0.75** (changed 5 Dec from val ≥ 0.70 on all pairs, see D22).

Rules for anyone (and any Claude) working from this list:
- Don't edit the Google Sheet. Owners update it themselves.
- Don't edit the shared launcher `notebooks/kaggle_launcher.ipynb`. Change only `REF` and `CMD` in your own copy on Kaggle.
- Don't commit or push without showing the diff to the person first.
- Runs use the runner's own Kaggle GPU quota and are started by hand (D3).
- Log every run in `results/results_sheet.csv` and the matching decision (D-number) in `docs/decisions.md`.

---

## 1. Rerun distillation seed 1 (now)

**Who:** anyone with the teacher CSV attached (see "Data you need" below).

Kaggle setup: open the launcher, set **Accelerator GPU T4 x2** and **Internet on**. Under **Add Input**, add **both** `hamxa296/phototriage-keepr` and the dataset that holds `qwen7b_train.csv`. Paste the following into the settings cell, then **Save Version → Save & Run All**. It takes about 25–30 min.

```python
REF = "main"
CMD = "python -m keepr.make_pairs --root $DATA && T=$(find /kaggle/input -name qwen7b_train.csv | head -1) && if [ -z \"$T\" ]; then echo 'ERROR: teacher CSV not found, add the teacher dataset as input'; exit 1; fi && echo teacher=$T && python -m keepr.train --config configs/distill_effb0.yaml --set seed=1 run_name=20261204_effb0kd_none_s1b output_dir=/kaggle/working/outputs data.image_root=$DATA train.distill.teacher_csv=$T train.distill.weighting=none train.distill.lambda=0.5 && python -m keepr.evaluate --pred /kaggle/working/outputs/20261204_effb0kd_none_s1b/preds/20261204_effb0kd_none_s1b_test.csv --val /kaggle/working/outputs/20261204_effb0kd_none_s1b/preds/20261204_effb0kd_none_s1b_val.csv"
```

**How to tell it worked:**
- [ ] The log prints `teacher=/kaggle/input/...qwen7b_train.csv`.
- [ ] Before epoch 0, a line starts with `distill: teacher ...`.
- [ ] Every epoch line includes `distill_loss`.
- [ ] If none of these appear, distillation was **off**. Don't log the run as distillation.

**Then:** paste the full output into Claude. Add a row `20261204_effb0kd_none_s1b` to `results/results_sheet.csv` and update D14.

## 2. Baseline seed 0 at 4 epochs (teammate, in parallel)

Needs only `phototriage-keepr`, no teacher. It gives a clean 4-epoch seed-0 baseline to compare with distillation seed 0. The old seed-0 baseline ran for 10 epochs.

```python
REF = "main"
CMD = "python -m keepr.make_pairs --root $DATA && python -m keepr.train --config configs/baseline_effb0.yaml --set seed=0 run_name=20261204_effb0_s0e4 output_dir=/kaggle/working/outputs data.image_root=$DATA train.epochs=4 && python -m keepr.evaluate --pred /kaggle/working/outputs/20261204_effb0_s0e4/preds/20261204_effb0_s0e4_test.csv --val /kaggle/working/outputs/20261204_effb0_s0e4/preds/20261204_effb0_s0e4_val.csv"
```

- [ ] Run, paste the output, then log the row `20261204_effb0_s0e4` and update the D9 seed-0 note.

## 3. Distillation seed 2

Same command as step 1, with `seed=2` and `_s2` in place of `_s1b` in all four places.

- [ ] Run, then log it.
- [ ] Compute the 3-seed mean ± std of distillation (`none`) against the baseline 0.730 ± 0.018, and write the conclusion in D14.

## 4. Friday deliverables (feasibility decision)

- [ ] Fill in the scorecard in `docs/planning/feasibility_checklist.md` with the real numbers:
  - val 0.663, grey zone
  - seed std 0.018, pass
  - browser 63.2 ms, pass
  - ECE 0.117, pass
  - student ÷ CLIP 0.99 on val / 0.91 on test
  - VLM order-consistent pairs 0.892, gate pass on 7% of pairs
- [ ] Two plots: use the existing ones in `results/baseline_effb0/<run>/`, namely `reliability.png`, `reliability_scaled.png` and `risk_coverage.png`.
- [ ] Write a one-page memo: GO on Phototriage, with the risks (val 0.66 < 0.70 target; distillation gives no gain so far).
- [ ] Write the decision under "Feasibility decision (Fri 4 Dec 2026)" in `README.md`.
- [ ] Sheet owners mark these rows Done: VLM probe, both-orders CSV, CPU report, and "B and C each rerun one training job".

## 5. Accuracy work toward the 12 Dec target (val high-agreement ≥ 0.75, D22)

These are in priority order. Each needs a small code change, then a run. Report the change before running.

1. [ ] **Pair-consistent augmentation.** In `src/keepr/data.py`, img_a and img_b currently get independent random crops and flips, which adds noise to the comparison. Use the same crop and flip for both images.
2. [ ] **Soft labels.** Train on vote_frac instead of 0/1.
3. [ ] **Gentler fine-tuning.** Backbone lr about 1e-5 with head lr 1e-4, 2–3 epochs, early blocks frozen. Val loss rises after epoch 1 in every run, which points to overfitting.
4. [ ] **CLIP-head teacher** (0.806) instead of the VLM. Cross-fit its train-pair predictions by series (k folds).
5. [ ] Input size 288 or 320.
6. [ ] A stronger backbone, only if 1–5 don't reach 0.70.

Skip blur and colour augmentations: they change exactly the quality cues the model has to judge.

---

## Data you need

| What | Where it is | Who needs it |
|---|---|---|
| `phototriage-keepr` (images) | Kaggle dataset `hamxa296/phototriage-keepr`, already shared | Everyone running training |
| `qwen7b_train.csv` (teacher labels for 10,940 train pairs, Run 4) | Output of the teacher-labelling notebook on the **teacher owner's** Kaggle account. Not in git (`teacher/` is gitignored) | Only for distillation runs (steps 1 and 3) |
| `qwen7b_val.csv` (500 val probe pairs) | Teacher owner's laptop at `teacher/`, and the probe notebook output | Only for `keepr.teacher report` |

### Sharing the teacher CSV with a teammate

**Option A: the teacher CSV is already a Kaggle dataset.** It probably is, because it was attached as an input for Run 5.
1. On Kaggle, go to **Your Work → Datasets** and open the dataset that has `qwen7b_train.csv`.
2. Click **⋮ / Settings → Sharing**. Add the teammate's Kaggle username as **Viewer**, then save.
3. The teammate adds it in the launcher with **Add Input → Datasets → "Shared with you"**, or searches for it by name.

**Option B: the CSV exists only as notebook output.**
1. Open the Run 4 notebook (the one that ran `keepr.teacher label` on train). Choose the version that finished, then open the **Output** tab.
2. Click **New Dataset**, or **Create Dataset** from the output. Name it, for example, `keepr-teacher-qwen7b`. Private is fine.
3. Share it as in Option A.

**Option C: send the file directly** (it's under 1 MB).
1. Run 4 notebook → **Output** tab → click `qwen7b_train.csv` (it may sit under `teacher/`) → **Download**.
2. Send the file. The teammate uploads it on Kaggle via **Datasets → New Dataset**, then adds that dataset as an input.
3. Optionally, also save it locally as `teacher/qwen7b_train.csv`. It stays out of git.

The command finds the file anywhere under `/kaggle/input`, so the dataset name doesn't matter. The file name must stay `qwen7b_train.csv`.

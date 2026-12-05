# Face check set: how to label the ~200 face crops (sheet row 36)

> Version 1.0 · 5 Dec 2026 · Contract: `data/face_check.csv` in [`file_contracts.md`](file_contracts.md)

**Why.** `python -m keepr.face_labels` (D20) gave 2,392 Phototriage faces automatic labels from rules: eyes open (eye-aspect ratio), smile (MediaPipe blendshape), looking at camera (head yaw/pitch ≤ 20°), sharp (Laplacian variance). The rule thresholds were fit on CEW/CelebA, never on Phototriage, so nobody knows yet how often they are right on our photos. A person labels ~200 crops; we compare. This is evaluation only: it never trains or sets a threshold. It must be a human: labels from another model would only measure agreement between two models.

**Sampling.** At most one face per photo; about half the faces come from the rarer pseudo-labels (closed eyes, not smiling, blurry, looking away) so each label has enough "no" examples to measure. Prevalence is therefore not natural: report balanced accuracy.

## Steps

1. **Make the page (once, ~5 min on Kaggle CPU).** The images live in the Kaggle dataset `hamxa296/phototriage-keepr`, so the page is built there:
   ```bash
   python scripts/kaggle_run/push.py --slug keepr-face-check --ref main --no-gpu \
     --dataset hamxa296/phototriage-keepr \
     --job 'facecheck=python -m keepr.face_check --image-root $DATA --out /kaggle/working/face_check.html'
   python -m kaggle kernels output hamxa296/keepr-face-check -p face_check_out
   ```
   Output: `face_check.html` (one file, ~5–10 MB, crops inside) and `face_check.ids.csv`.
2. **Label (~30–40 min).** Open `face_check.html` in Chrome or Edge. Type your initials, press Enter. For each face (left: zoomed crop; right: whole photo with an orange box), answer 5 questions with **Y** (yes), **N** (no), **U** (can't tell). **X** = not a real face. The page moves on by itself; ← → go back and forth. Change "Photo type" (portrait / group / selfie / other) by clicking if the guess is wrong. Answers are saved in the browser, so you can close it and come back on the same computer.
3. **Save.** Click **Download face_check.csv**, put it in the repo at `data/face_check.csv` (git-ignored) and in the project files.
4. **Score.** `python -m keepr.face_check score --labels results/face_labels/face_labels.csv --check data/face_check.csv` prints accuracy and balanced accuracy of each pseudo-label against the human answers. Log the numbers in `docs/decisions.md`.

**Questions, and how to answer the hard cases.**
- *Eyes open?* Half-closed mid-blink = N. Sunglasses hiding the eyes = U.
- *Smiling?* Any visible smile, teeth or not = Y.
- *Looking at the camera?* Face turned toward the camera, roughly frontal = Y; profile or looking clearly away = N.
- *Sharp?* Judge the face only, at the zoom shown. Motion blur or out of focus = N.
- *Part of the face covered?* Hand, hair over an eye, mask, object, another head = Y. Normal clear glasses = N.

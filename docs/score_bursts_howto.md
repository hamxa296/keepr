# Scoring your own bursts (private shifted test)

Photos never leave your machine and never go into git; only the aggregate scores do.

## 1. Folder format

```
<root>/
  burst_01/            IMG_1.jpg  BEST_IMG_2.jpg  IMG_3.jpg
  burst_02_candid/     ...        (_candid suffix = candid / unposed burst, reported separately)
```

- One folder per burst, 2+ shots of the same moment.
- Rename the shot(s) you would keep to `BEST_<name>`. Several `BEST_` files = all acceptable (tie).
- The model is right if its top pick is any `BEST_` file.
- If every shot in a burst is fine (no shot you would delete), name the folder `burst_NN_allgood` instead
  of marking a `BEST_`. These have no wrong answer; the scorer reports how often the model says "Not sure"
  on them, and reports top-1 / pairwise only on bursts with a real loser.

To make the folders from a camera roll (copies, originals untouched):

```
python scripts/group_bursts.py --src <photos> --dst <root>
```

## 2. Checkpoint

Download the final checkpoint from the private Kaggle dataset `hamxa296/keepr-final-robust`
(ask hamza for access), e.g. `python -m kaggle datasets download hamxa296/keepr-final-robust -p kout_final --unzip`.
Score with `--temp 1.383` (its fitted temperature). The older locked model is `hamxa296/keepr-final-ckpt`.

## 3. Optional: dev set and blend tuning

```
python scripts/prelabel_dev.py --src <photos> --dst <dev root> --exclude <test root> --ckpt <best.pt>
python scripts/tune_fusion.py --dev <dev root> --test <test root> --ckpt <best.pt>
```

Tune only on the dev set. Face-check accuracy:
`python -m keepr.face_check score --labels results/face_labels/face_labels.csv --check results/face_check/face_check.csv`

## 4. Score

```
pip install -r requirements.txt opencv-python open_clip_torch
python scripts/score_bursts.py --root <root> --ckpt kout_final/<run>_best.pt --out my_scores.json
```

Prints top-1 match (vs chance) and pairwise accuracy (BEST_ shot vs each other shot), for all,
posed and candid bursts. Send `my_scores.json` back, not the photos.

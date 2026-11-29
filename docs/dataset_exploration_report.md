# Phototriage dataset exploration report

**Date:** 29 Nov 2026 · **Author:** [B] data + evaluation · **Source:** executed notebook
[`notebooks/initial_dataset_exploration.ipynb`](../notebooks/initial_dataset_exploration.ipynb)
(updated version of `01_dataset_exploration.ipynb`; Kaggle CPU session, Python 3.13, Pillow 13.0,
full decode of every image).

**Dataset on Kaggle:** `/kaggle/input/datasets/hamxa296/phototriage-keepr/` (read-only, not modified).

Every number comes from the notebook output, or from the dataset's own README / `test.m`
printed by the notebook. **[assumption]** marks inferences that still need checking.

---

## 1. Decisions before resizing and building `pairs.csv`

| # | Decision | Evidence | Recommendation |
|---|---|---|---|
| D1 | **Geometry:** 256×256 square, or short side 256 with aspect ratio kept | Aspect ratios 0.44–4.65; 31% portrait; raters' reasons mention framing and orientation | **Short side 256, aspect ratio kept**, as README / compute.md / checklist already say. Do the square crop or pad at training time |
| D2 | **RGBA → RGB** | 11,104 RGBA PNGs, **alpha fully opaque in all of them** | Drop the alpha channel; nothing is lost |
| D3 | **Output format** | 71% PNG / 29% JPEG, all named `.JPG` | Re-encode everything as real JPEG q=95, so the format matches the extension and is the same for every image |
| D4 | **File names** | Paths are used by `pairs.csv` | Keep the exact relative paths and names |
| D5 | **EXIF rotation** | 0 rotated images | Nothing to do; strip metadata |
| D6 | **Exact duplicates** | 4 byte-identical groups | Mirror the files 1:1 and handle them in `pairs.csv` (4.2) |
| D7 | **Test set** | **Official test labels are withheld** (README) | **Decided (D6):** official val → our test, 10% of train series → our val (5.1) |
| D8 | **`vote_frac` source** | Col 3 is a Bradley–Terry ratio; raw votes are in the reviews | **Decided (D6):** col 3 is `vote_frac`; reviews are used only for `n_votes` (the LEFT/RIGHT direction didn't match the compareID order) |

---

## 2. Structure and counts

```
phototriage-keepr/                       20,536 files, 12.72 GB
├── test/
│   ├── test_imgs/                        2,555 images
│   ├── README.txt
│   └── test_pairlist.txt                 2,585 pairs, 967 series, no labels
└── train_val/
    ├── train_val_imgs/                  12,988 images
    ├── reviews_trainval/reviews_trainval/ 4,986 JSON files (000001.json … 005953.json)
    ├── README.txt
    ├── test.m                            official evaluation script
    ├── train_pairlist.txt               12,075 pairs, 4,560 series
    ├── val_pairlist.txt                    483 pairs, 195 series
    └── train_val_series.mat              4,755 series records
```

- **Images:** 15,543, all named `{series:06d}-{index:02d}.JPG`. The README confirms this naming.
- **Series:** 5,953 by filename, with 1–8 photos per series (mean 2.61). Official split: 4,560 / 195 / 967.
  Test and train_val share no series.
- **Compared with the paper:** 15,545 photos reported, 15,543 here, so **2 fewer**.

## 3. Images

| Property | Result |
|---|---|
| Readable (full decode) | 15,543 / 15,543. **0 corrupted** |
| Real format | **PNG 11,104 (71.4%)**, JPEG 4,439 (28.6%). All have the extension `.JPG` |
| Colour | RGBA 11,104, **all fully opaque** (0 images with any transparent pixel); RGB 4,439; 0 grayscale |
| Width / height | width 449–5,184 (median 894); height 264–5,184 (median 670) |
| Short side | min **264**, median 670, 99th percentile 900, max 3,456. **0 below 256** |
| Long side | min 614, median 894, 95th percentile 1,200, max 5,184 |
| Distinct sizes | 209. Top: 894×670 (4,591), 670×894 (2,759), 948×632 (2,641) |
| Shape | landscape 10,534 (67.8%), portrait 4,881 (31.4%), square 128 (0.8%) |
| Aspect ratio | 0.44–4.65, median 1.33; peaks at 3:4, 4:3, 3:2, 16:9 |
| EXIF | 30 with orientation 1, none rotated |
| Small or empty files | none |

**Mismatch with the README:** the README says images are "resized in 800x800 with its aspect
ratio preserved". In this copy the median long side is 894 and some images are up to 5,184 px.
Either the uploader used other source files or the README is out of date. This has no effect
on our resize, but it is a question for the uploader (together with the PNG conversion).

## 4. Data quality

### 4.1 Corrupted, missing and small files
None. The run reported no image warnings.

### 4.2 Exact duplicates (SHA-256)
| Files | Same series? | Action in `pairs.csv` |
|---|---|---|
| `000597-01` = `000597-02` | yes | drop pair (597, 1, 2) |
| `000597-03` = `000597-04` | yes | drop pair (597, 3, 4) |
| `000246-01` = `000246-02` | yes | drop pair (246, 1, 2) |
| `001204-01` = `001205-02` | **no** | put series 1204 and 1205 in the same split |

### 4.3 References from the review files
The fixed matching (`1-1.JPG` ↔ `000001-01.JPG`) found **0 missing images** in the 3 review
files loaded. The other 4,983 files were not loaded; they will be checked when building `pairs.csv`.
`000002.json` contains 1 fully duplicated review row.

## 5. Annotations

### 5.1 Pair lists (format confirmed by the README)
`train_pairlist.txt` and `val_pairlist.txt` use the format
`SERIES_ID PHOTO1_IND PHOTO2_IND PREFERENCE_RATIO_of_PHOTO1_OVER_PHOTO2 RANK_of_PHOTO1 RANK_of_PHOTO2`.

- `PREFERENCE_RATIO` ranges from 0.01 to 0.99 (mean 0.499). `test.m` says it is
  "calculated by Bradley-Terry model", so it is **a modelled probability, not a raw vote fraction**.
- Rank 1 = most preferred photo in the series.
- **Official protocol (`test.m`):** pair accuracy on pairs with ratio > 0.7 or < 0.3, plus a
  series-level log-likelihood over the pairs that include each series' rank-1 photo.
  This matches our README's ">70% agreement" rule.

**The official test set has no labels.** Its README says it "doesn't include the groundtruth
scores and photo ranking". Results were meant to be submitted to the benchmark website, and
whether that site still works is unknown. So:
- We **cannot** report accuracy on the official test split from this data.
- **Decided by the team ([decisions.md](decisions.md) D6, `python -m keepr.make_pairs`):** the
  official **val** (195 series, 483 pairs) becomes our **test**, 10% of the official train series
  (seed 0) become our **val**, and the rest is **train**. The >0.7 / <0.3 filter gives the headline
  test pairs. Published work reports on the official val pairs, so our numbers stay comparable.
  The official test images can still be used for unlabelled work (VLM teacher, app demos).

### 5.2 `train_val_series.mat`
One variable, `train_val_series`, with **4,755 records = 4,560 train + 195 val series**. Each
record looks like `(series_id, n_photos, [Bradley–Terry score per photo], [rank per photo])`, e.g.
`(3, 2, [0.600, 0.400], [1, 2])`. **[assumption]** The field names were not printed; the
meaning comes from the README ("Bradley-Terry scores") and from the values.

### 5.3 Review JSON files (raw votes)
- 4,986 files, one per series. Each review has `compareID1`, `compareID2` (0-based), `compareFile1`,
  `compareFile2` (`S-I.JPG`, 1-based, unpadded), `userChoice` (`LEFT`/`RIGHT`), and `reason`
  (a list of 2 strings).
- One row = one rater's vote. A pair can appear in both orders, so votes must be counted after
  sorting the two photo indices.
- In the 3 files loaded: 37, 140 and 10 votes.
- **[assumption]** `LEFT` = the vote went to `compareFile1`. This has to be checked by
  recomputing vote fractions and comparing them with the BT ratio direction before using it.

### 5.4 Still open
- **4,986 review files vs 4,755 train+val series: 231 extra.** Also, 5,953 − 4,755 − 967 =
  **231 series** with images but no pair list. These are probably the same series (1-photo
  series, or something else). The check cell wasn't run yet; it is the first step of the
  `pairs.csv` notebook.
- Whether train and val series overlap (expected: no).

## 6. Risks for the pairwise pipeline

1. **No official test labels.** Handled by D6: the official val is our test (5.1).
2. **Pairs of identical images**, and one duplicate across two series (4.2).
3. **Index conventions:** files are 1-based, `compareID` is 0-based, and review filenames are
   unpadded. Unit-test the mapping on hand-checked series.
4. **Format mixed with content** (71% PNG). Removed by re-encoding everything as JPEG (D3).
5. **Square geometry:** a squash stretches 4:3 photos by 1.33× and 3:2 by 1.5×; a centre crop
   removes 25–33% of the frame. Raters judged that framing.
6. **BT ratio vs raw fraction:** the 0.7 threshold is defined on the BT ratio. Keep that for
   the protocol, and keep `n_votes` so that pairs with few votes can be down-weighted.

## 7. Questions for the dataset uploader

1. Why are 71% of the `.JPG` files PNG, and why are the sizes larger than the README's 800 px?
   Converted on upload, or a different source?
2. Which 2 images are missing compared with the paper (15,543 vs 15,545)?
3. Does the Phototriage benchmark website still accept test submissions?

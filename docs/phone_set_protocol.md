# Shifted phone-photo set: collection and labelling protocol

> **Version 1.1** · 6 Dec 2026 (deadline moved to 13 Dec, D28) · Owner: Person B · Sheet: "Phone-photo protocol + Label Studio"
> Tools: [`scripts/phone_set.py`](../scripts/phone_set.py), Label Studio config [`configs/label_studio/phone_pairs.xml`](../configs/label_studio/phone_pairs.xml).

## Why this set exists

Phototriage photos are mostly older compact-camera and DSLR shots. Keepr is meant for today's phone albums: night shots, selfies, group photos, motion. The roadmap (H3, E7) asks whether accuracy and the "abstain on the least sure 20%" gain **still hold under that shift**. This set answers that question once, on the final model.

**Hard rule (AI341 brief, roadmap):** the set never trains, tunes or picks anything. No threshold, temperature, checkpoint or hyperparameter is chosen by looking at it. It is evaluated **once**, on the locked final model, by 15 Dec. If anyone peeks earlier, write it in `docs/decisions.md`.

## What we collect

| Item | Target |
|---|---|
| Contributors | 5 friends (plus the 3 of us if short) |
| Series per contributor | 20–30, total 100–150 |
| Photos per series | 2–6 near-duplicates of one moment (burst, or several taps of the shutter). Series with more than 6: the contributor keeps the 6 they'd look at |
| Mix to aim for | about ¼ each: night / low light, selfies, groups (3+ faces), motion (kids, pets, sport). Rest: anything |
| Owner's pick | for each series, the photo the contributor actually kept or would keep |

Why 2–6: every pair inside a series gets labelled, so a series of n photos gives n(n−1)/2 pairs. Six photos give 15 pairs. With about 120 series at ~6 pairs each, that is ~700 pairs; at 3 raters and ~5 s per pair, about **1 hour per rater**.

## Consent (human step: do this before anyone sends photos)

Send each friend this message and keep their written "yes" (a chat reply is enough) in a private note, not in git:

> We're building Keepr, a uni project (AI341) that picks the best shot from a burst of similar phone photos. Could you share 20–30 bursts from your phone (2–6 near-identical photos each)? They will be used **only to test** the model, never to train it, and only our 3-person team and our course supervisor will see them. We strip location data and resize them. We won't publish any photo; if we want one in the report or paper, we'll ask you first. You can ask us to delete them any time. Please only send photos where everyone in them would be fine with this. OK?

- Only photos where the people shown would agree. No children unless their parent is the contributor and agrees.
- Photos stay in a **private** Kaggle dataset or private Drive folder shared with the team only. Never commit them to git (`data/` is git-ignored).
- A photo goes in the report or paper only with a fresh, specific yes from the contributor and the people in it.

## How contributors send photos

Ask for a shared folder (Drive / WhatsApp "send as document", so the phone doesn't recompress) laid out as one folder per series:

```
<contributor name>/
  night-dinner/      IMG_1201.jpg IMG_1202.jpg IMG_1203.jpg
  selfie-beach/      ...
```

Plus one line per series in a text file or chat: `series folder name → photo they kept`. This is the owner's pick.

## Cleaning (CPU, a few minutes)

```bash
python scripts/phone_set.py prepare --src <downloaded folders> --dst data/raw/shifted
```

This fixes rotation from EXIF, **drops all EXIF (GPS location, device serial)**, resizes to 1024 px on the long side, and renames to `<contributor>_<series>/01.jpg …` so filenames leak nothing. It writes `data/raw/shifted/manifest.csv` (`series_id, contributor, img, original_name, n_in_series`). Record each owner's pick as `data/shifted_owner_pick.csv` with columns `series_id, img` (use `original_name` in the manifest to map their filename). iPhone HEIC files need `pip install pillow-heif`.

## Labelling in Label Studio

**Why pairs, not "pick the best of the series":** the model is a pairwise scorer and our metrics (pair accuracy, high-agreement accuracy, ECE, risk–coverage) are pairwise, the same as Phototriage. Labelling pairs gives a `vote_frac` per pair, directly comparable with the Phototriage test set. The owner's pick gives a second, series-level check (does the model's top photo match what the owner kept?).

**Why randomised left/right and a "Can't decide" button:** our VLM teacher showed how strong position bias can be (it picked the second photo 96% of the time, D15). Each task's left/right order is random (`left_is_a` is stored), so any rater bias toward one side cancels. "Can't decide" counts as half a vote for each side; those pairs are the toss-ups the model should learn to abstain on, so they are kept, not thrown away.

### Setup (one laptop, 10 minutes)

```bash
pip install label-studio
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$PWD/data/raw     # Windows: set ... with the full path
label-studio start          # opens http://localhost:8080
```

1. Create a project "Keepr shifted set". **Labeling Setup → Code**: paste [`configs/label_studio/phone_pairs.xml`](../configs/label_studio/phone_pairs.xml).
2. **Settings → Cloud Storage → Add Source Storage → Local files**, absolute path `<repo>/data/raw/shifted`, and leave "Treat every bucket object as a source file" **off** (tasks come from the JSON below).
3. Make the tasks and import `data/shifted_tasks.json` (**Import** button):
   ```bash
   python scripts/phone_set.py tasks --root data/raw/shifted --out data/shifted_tasks.json
   ```
4. **Settings → Annotation**: set "Minimum annotations per task" (overlap) to **3**, 100% of tasks, and "Show tasks in random order".
5. Invite 3 raters (Organization → Add people). A contributor must **not** rate their own series (they know which one they kept): give each rater a filtered view that hides their contributor prefix, or have the 3 teammates rate everything while friends don't rate at all. The second is simpler; use it.

Hotkeys: `1` left, `2` right, `3` can't decide. The optional "why" boxes (eyes, smile, blur, framing, lighting) feed the failure-case analysis (E8) and cost nothing if skipped.

### Rater instructions (put in the project's "Instructions" field)

> These two photos are from the same moment. Pick the one you would keep in your album. Judge the photo, not the person: eyes open, expression, sharpness, framing, light. If they're honestly equally good, press "Can't decide". Don't overthink it: about 5 seconds per pair.

### Export to our file format

**Export → JSON**, then:

```bash
python scripts/phone_set.py collect --export <export.json> --out data/shifted_pairs.csv
```

`data/shifted_pairs.csv` has the `data/pairs.csv` columns (`pair_id, series_id, img_a, img_b, label, vote_frac, split=shifted, n_votes, high_agreement`) plus `n_unsure`, `n_raters` and `tie` (`vote_frac` = 0.5, no majority; excluded from accuracy, kept for abstention). Upload `data/raw/shifted/` and the two CSVs as a **private** Kaggle dataset (`keepr-shifted`) shared with the team only.

## Evaluation (once, final model only)

1. Score every pair with the final student (`p_a`), same pipeline as Phototriage test; temperature **T from Phototriage val**, not from this set.
2. Report with `python -m keepr.evaluate`: accuracy (all non-tie pairs and high-agreement), ECE before/after T, risk–coverage and the abstain-on-20% gain. Compare with the Phototriage test numbers (H3: the gain should still be ≥ 5 points).
3. Series level: the model's top photo per series (highest summed pairwise win probability) vs the owner's pick; report top-1 agreement and the chance rate (1/n per series).
4. Break down by tag (night / selfie / group / motion) if each has ≥ 20 series; otherwise report overall only.
5. Log the result, good or bad, in `docs/decisions.md`.

## Checklist

- [x] Protocol, Label Studio config, cleaning / task / export script (Claude, 5 Dec; tested on synthetic photos: rotation fixed, EXIF removed, votes mapped back through the random left/right order)
- [ ] Consent message sent to 5 friends, yeses saved privately (human)
- [ ] Photos collected and cleaned (`prepare`), owner picks recorded
- [ ] Label Studio project set up, 3 raters done
- [ ] `shifted_pairs.csv` exported, private Kaggle dataset `keepr-shifted` made
- [ ] Evaluated once on the final model (by Wed 9 Dec, tracker task 6)

# Keepr — Event grouping for large folders (design)

> **Version 1.1** · 10 Dec 2026 · Status: **built** in `app/lib/events.ts` (decision [D41](../decisions.md); changes from this design are listed there: 30 s burst limit, identical-stamp collapse rule, 0.05 pixel margin). v1.0 (5 Dec): design approved, [D24](../decisions.md).
> Scope: the end-of-project grouping add-on (runs before the ranker, no retraining of the ranker). Use case that drives it: a whole conference folder, hundreds to a few thousand photos.

## 1. What the app does today (`app/lib/bursts.ts`, `app/app/bursts/page.tsx`)

1. Files are sorted **by filename** and scored one at a time. Per photo we keep two vectors:
   - `embed`: the scorer's pooled backbone features (MobileNetV3/EffNet, L2-normalised), and
   - an 8×8 colour layout (standardised per channel).
2. Similarity of two photos = `0.75 · cos(embed) + 0.25 · cos(layout)` (D19).
3. **One level** of average-linkage agglomerative clustering, stopped when the closest pair of groups is below the slider threshold (0.30 "same event" … 0.80 "near-identical burst", default 0.45).
4. In each group the ranker picks one photo, with a "Best" or "Not sure" badge.

**What it does not use:** no EXIF time, no GPS, no file dates, no faces, no person identity. Filename order is only for display.

**What that means for a conference folder:**

| Situation | What happens now | Why |
|---|---|---|
| Prize ceremony: same stage, same presenters, recipient changes | All recipients collapse into one group, so **one** "Best" for the whole ceremony | The embed sees "stage + 3 people + certificate"; one changed face is a small part of the image. The scorer was trained to rank quality, not identity. |
| Talks: same podium, a new speaker per paper | Usually one group for the whole session | Same reason: background dominates. |
| Two different rooms with similar look | May merge | No time or place signal. |
| 2,000 photos | Slow: clustering is O(n³) (~8·10⁹ steps), and the n×n matrix is 4M entries | Written for "a few hundred". |
| Validation | Only Phototriage val series (median 2 photos per series, ARI 0.856) | No event-scale or person-level test yet. |

So no: the current code does not handle this scenario. It groups by "looks the same".

## 2. Proposed pipeline

```
photos ─► read EXIF (time, sub-seconds, camera, GPS) ─► trust check ─┐
       └► scorer: score + embed;  BlazeFace: faces ─► face embeddings ┤
                                                                       ▼
            Level 1  EVENT   : split on large time gaps / GPS jumps (only if trusted)
            Level 2  SCENE   : visual clustering, constrained to neighbours in time
            Level 3  SUBJECT : split a scene where the *changing* person changes
            Level 4  BURST   : near-duplicates (today's clustering, high threshold + seconds apart)
                                                                       ▼
                        ranker picks Best per burst  →  per subject  →  per scene
```

The slider stops being a raw threshold and becomes a level picker: **Event · Scene · Person · Burst**.

### 2.1 Timestamps and GPS, with a trust check

**Which fields.** `DateTimeOriginal` (+ `SubSecTimeOriginal`, `OffsetTimeOriginal`), then `CreateDate`. **Never** `file.lastModified` or EXIF `ModifyDate`: those are the copy/download/edit time, the exact failure hamza described. Parse in the browser with `exifr` (reads only the file header, fast). Also read `Make`/`Model` (camera id) and GPS lat/lon.

**Trust check per folder, then per camera** (each is a cheap rule, all must pass):

| Check | Rule (starting values, tuned on our test folders) | Catches |
|---|---|---|
| Coverage | ≥ 70% of photos have `DateTimeOriginal` | WhatsApp / social-media exports that strip EXIF |
| Not collapsed | No more than ~20 photos share one second, and the folder's time span ≥ 1 s per 3 photos | Transfers that stamped every file with the same time |
| Plausible | Dates after 2000 and not in the future | Reset camera clocks (1970, 2000-01-01) |
| Agrees with the pixels | Photos adjacent in time are visually more similar than random pairs (median cos of time-neighbours − median cos of random pairs ≥ 0.1) | Shuffled or wrong clocks, mixed folders |

- If the check fails: **visual only** (Levels 2–4 without the time term, no Level 1), and the UI says "Timestamps look unreliable, grouping by content only".
- Photos with no EXIF in a trusted folder: the time term is simply dropped for pairs that involve them (no penalty).
- **Several cameras** (two photographers, one phone): each camera's clock is checked separately. Clocks are often minutes or an hour apart; optional later step: estimate each camera's offset from cross-camera near-duplicates (same moment, two angles).
- **GPS** indoors is noisy and at a conference nearly constant, so it is used only at Level 1: a jump > 1 km starts a new event (different venue or day trip). Never used to split scenes.

### 2.2 Level 1: Events from time gaps

Split the time-sorted list wherever the gap is unusually large **for this folder**: gap > max(15 min, mean + 2·sd of log-gaps in a sliding window). An adaptive threshold matters because photographers shoot in bursts with long idle gaps; a fixed "1 hour" rule fails both a fast-paced ceremony and a slow day. This is the classic approach in photo-album work (PhotoTOC, Platt et al. 2003; Cooper et al. 2005).

### 2.3 Level 2: Scenes, clustered along the timeline

Inside an event: the same clustering as now, with two changes.
- **Combined distance:** `d = d_visual + λ · min(1, |Δt| / τ)` with τ ≈ 10 min, so two photos that look alike but are hours apart are pushed apart.
- **Time-constrained merging:** only groups that are neighbours in time (within a window of K photos or T minutes) may merge. This is "connectivity-constrained" agglomerative clustering. It turns O(n³) into roughly O(n·K), so 2,000 photos run in under a second, and it matches reality: a scene is a stretch of time.
- If time is untrusted, the constraint is dropped and a speed fix is used instead (cluster each block of ~300, then merge block centroids).

### 2.4 Level 3: Person-aware split (the prize-ceremony fix)

Idea: in one scene, some people are **constant** (dean handing certificates, session chair) and one person **changes** (recipient, speaker). Split the scene where the changing person changes.

1. Faces: BlazeFace, already in the app with tiling for small faces (D10).
2. Face embedding: a small face-recognition net (MobileFaceNet-class, ~4 MB, 128–512-d, ArcFace-style) in onnxruntime-web, on aligned 112×112 crops. Only faces above a minimum size (e.g. 40 px) are embedded.
3. Identities: cluster face embeddings within the scene (cosine threshold ~0.5, tuned).
4. Roles: an identity seen in ≥ 50% of the scene's photos is **constant**; the rest are **varying**. The "subject" of a photo is its largest, most central varying face.
5. Split: walk the scene in time order (or by subject cluster if time is untrusted) and start a new sub-group when the subject identity changes.
6. Photos with no usable face (turned away, too small): inherit the sub-group of their nearest neighbour in time, or in embed space if time is untrusted.

Result: each recipient / each speaker gets their own sub-group and their own "Best".

### 2.5 Level 4: Bursts

Today's clustering inside each subject sub-group at a high threshold (~0.6), plus Δt ≤ 10 s when time is trusted. The ranker then picks Best per burst and per sub-group.

## 3. Why this design over the alternatives

| Choice | Alternatives considered | Why this one |
|---|---|---|
| Rule-based EXIF trust check | Trust EXIF always; ignore time completely; learn a "clock is wrong" classifier | Always-trust breaks on exactly the transfer case; ignoring time throws away the strongest event signal; a classifier needs labelled broken folders we don't have. Rules are explainable in the paper and cheap. |
| Hierarchy (event → scene → subject → burst) | One flat clustering with a slider (today); HDBSCAN | One threshold can't be both "same ceremony" and "same recipient". HDBSCAN finds density clusters but has no notion of time order or of people. A hierarchy also maps directly to the UI. |
| Time-constrained agglomerative | Plain agglomerative on all photos; k-means | Plain is O(n³) and merges look-alike scenes hours apart; k-means needs k and gives spherical clusters. |
| Face embeddings for the person split | Re-use the scorer embed on person crops; person re-ID (OSNet, clothing-based); CLIP on crops; a VLM caption ("who is receiving") | The scorer embed was trained for quality, not identity. Re-ID handles backs/turned people but is heavier and confused by uniform dress codes (suits, gowns). CLIP crops encode "a man in a suit", not who. VLMs are too slow for the browser. In ceremony and talk photos the subject usually faces the camera, so faces are the cheapest strong signal. Re-ID stays as a fallback idea. |
| Constant vs varying roles | Split whenever any face set changes | The presenters entering/leaving frame would cause false splits; only the changing person matters, as hamza said. |
| No retraining | Train a grouping model end to end | No labelled event data, no time before the 13 Dec deadline; everything here uses existing nets plus rules. |

## 4. How we evaluate it

**Data.**
- **Burst level:** Phototriage val series, exactly as D19 (keeps the ARI ≥ 0.85 baseline).
- **Event-scale test folders (new):** 2–3 real conference or university-event folders (ideally 300–1,000 photos each, original files with EXIF, from more than one camera). Hand-label each photo with `event_id, scene_id, subject_id, burst_id` in a CSV (`data/event_labels/<folder>.csv`). ~1–2 h of labelling per 500 photos. Used only for testing (thresholds tuned on one folder, reported on the others).
- Public sets (PEC, Bossard et al. 2013; CUFED, Wang et al. 2016) give whole event albums but no scene/person labels; at most usable for the event level.

**Stress tests (made from the labelled folders):**
1. *Transfer:* set every timestamp to one value. Expect the trust check to fire, and accuracy to drop only to the visual-only number (not below).
2. *Stripped:* remove EXIF from all / from 50%.
3. *Clock skew:* shift one camera by +1 h.
4. *Shuffled:* permute timestamps (the "agrees with pixels" check should fire).

**Metrics.**
| What | Metric |
|---|---|
| Each level | ARI and NMI vs the hand labels (same as D19) |
| Event boundaries | Boundary F1 (a predicted split within ±1 photo of a true one counts) |
| Person split | Pairwise precision / recall on "same subject"; plus **subject coverage** = share of distinct recipients/speakers that get their own Best (the number hamza cares about) |
| Trust check | Detection rate on corrupted folders, false-alarm rate on clean ones |
| Speed | Seconds for 1,000 photos on a laptop (wasm), split into scoring / faces / clustering |

**Ablation table for the report:** visual only (today) → + time → + time + GPS → + faces; each row on clean and on "transfer" folders.

## 5. Effort (Claude build time + hamza's hands-on steps)

| Step | Claude | hamza |
|---|---|---|
| EXIF reader + trust check + Level 1 | ~1 h | — |
| Time-constrained Levels 2 and 4, level-picker UI | ~1.5 h | — |
| Face embedding model + Level 3 | ~2 h (model choice, ONNX in browser) | check licence is fine for a course/paper demo |
| Python mirror for evaluation (`scripts/check_events.py`) + stress tests | ~1.5 h | — |
| Labelled test folders | labelling helper page | collect 2–3 folders, ~1–2 h labelling each (teammates can split) |
| Run eval, write results | ~0.5 h | run locally / on Kaggle CPU |

## 6. Known limits
- Faces turned away or tiny are missed (BlazeFace limit, D10); those photos fall back to time/visual neighbours.
- Look-alike people (twins, uniform dress) can merge sub-groups.
- Two photographers with unsynchronised clocks need the offset step, otherwise Level 1 may split one scene.
- Face embeddings are biometric data: they stay in browser memory, are never saved or sent anywhere.

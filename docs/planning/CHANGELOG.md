# Planning docs changelog

Versions follow `MAJOR.MINOR` (see [README](README.md)). Newest first.

## Event grouping design

### 1.1 — 10 Dec 2026
- **Built** (decisions.md D41) in `app/lib/events.ts`. Changes from 1.0: burst time limit 30 s (was ~10 s), transfer-stamp rule = one identical stamp on > 50% of a camera's photos (was ≤ 20 per second), pixel-agreement margin 0.05 (was 0.1).

## Roadmap & Paper Plan

### 1.5 — 6 Dec 2026
- **AI341 deadline moved from 18 Dec to 13 Dec** (decisions.md D28). Checkpoints compressed to match the final phase tracker (6 / 9 / 11 / 13 Dec): the go/no-go check moves from 12 to 9 Dec, the shifted-set and plots checkpoint from 15 to 11 Dec. Header version also caught up (it still said 1.3 after the 1.4 change).

### 1.4 — 5 Dec 2026
- **12 Dec checkpoint target changed** (decisions.md D22, hamza): student val **high-agreement** pair accuracy ≥ 0.75, replacing val ≥ 0.70 on all pairs. Reason: even the CLIP ViT-B/16 head reaches only 0.670 on all val pairs; near-split votes cap that metric. H1 unchanged.

### 1.3 — 28 Nov 2026
- **Kaggle-only compute:** no lab GPU confirmed; the A2000 is optional. Compute line and VLM risk row updated; new risk row for running out of Kaggle quota.

### 1.2 — 28 Nov 2026
- **Compute changed:** no RTX 4090. The plan now runs on the lab RTX A2000 (12 GB) plus Kaggle T4 (30 h/week per teammate). Compute line added under the version header.
- VLM risk row updated: 7B in 4-bit on the A2000 or fp16 across T4 ×2, 3B in bf16 as fallback.

### 1.1 — 27 Nov 2026
- **H1 made like-for-like.** H1 now names the benchmark: on Phototriage high-agreement test pairs, the student (<10M params) must reach ≥95% of the pair accuracy of **our own CLIP ViT-B/16 Siamese baseline (86M)** trained on the same split, with ≥8× fewer parameters. FGAesQ's 0.779 is measured on FGAesthetics' re-annotated pairs, so it is now quoted as context only (unless FGAesthetics is released and we evaluate on it directly). TL;DR claim and the "bar is now clear" evidence bullet updated to match.
- **New baseline in E1:** CLIP ViT-B/16 Siamese, frozen features + head first, full fine-tune on the lab 4090 if time.
- **Face-head labels specified** (Method section): pre-train on CEW + CelebA attributes; pseudo-label Phototriage face crops with eye-aspect ratio (threshold set on CEW), Laplacian variance on fixed-size crops, head-pose yaw/pitch for gaze, CelebA-trained smile head. No dependency on the VLM teacher, which only adds labels if it passes the flip test.
- **New check set:** ~200 hand-labelled Phototriage face crops (owner: B) to measure pseudo-label and face-head accuracy.
- Moved to Markdown in the repo; PDF snapshot `Keepr_Research_Roadmap_v1.1.pdf`.

### 1.0 — 27 Nov 2026
- First version (PDF only, now in `archive/Keepr_Research_Roadmap_v1.0.pdf`).

## Paper Summaries

### 1.3 — 28 Nov 2026
- Compute notes now refer to Kaggle T4 instead of the lab A2000.

### 1.2 — 28 Nov 2026
- Three "Try this" / "Limits" notes that assumed the RTX 4090 now refer to the lab A2000 (12 GB) and Kaggle T4, with 4-bit loading for large VLMs.

### 1.1 — 27 Nov 2026
- Each of the 24 summaries expanded with three parts: *Concept explained*, *Limits to keep in mind*, *Try this*.
- Moved to Markdown in the repo; PDF snapshot `Keepr_Paper_Summaries_v1.1.pdf`.

### 1.0 — 27 Nov 2026
- First version: 24 papers, main idea / how it works / what we get (`archive/Keepr_Paper_Summaries_v1.0.pdf`).

## Feasibility Checklist

### 2.5 — 5 Dec 2026
- **Scorecard filled** with real numbers: data, seed stability, browser speed and trust pass; student val accuracy 0.663 is in the grey zone; student ÷ CLIP is 0.99 on val but 0.91 on test high-agreement (H1 miss); the Qwen teacher passes the gate on paper but is order-consistent on only 7.3% of pairs.
- **2 scorecard plots** from the 3 baseline seeds (`scripts/scorecard_plots.py`): reliability before/after temperature scaling, risk–coverage with the abstain-on-20% point.
- Phone-photo protocol and Label Studio config done (`docs/phone_set_protocol.md`); links to the feasibility memo.

### 2.4 — 28 Nov 2026
- Roles are Person A (GPU + training), Person B (data + evaluation) and Person C (app + deployment), not tied to names.

### 2.3 — 28 Nov 2026
- **Kaggle-only:** all GPU work on Kaggle T4 ×2 (30 h/week × 3 accounts); the lab A2000 is optional.
- Phototriage already uploaded as a private Kaggle dataset (done); new `phototriage-256` pre-resized dataset; starter notebook that clones the repo.
- Two jobs per T4 ×2 session; headless "Save & Run All" runs; fp16; run outputs shared as Kaggle datasets instead of Drive; quota split per person; GPU-hour logging.
- "How work flows" and "GPU plan" sections rewritten.

### 2.2 — 28 Nov 2026
- **Compute changed:** lab RTX A2000 (12 GB) + Kaggle T4 (30 h/week × 3 teammates) instead of the RTX 4090.
- VLM probe: Qwen2.5-VL-7B in 4-bit on the A2000, or fp16 across Kaggle T4 ×2; 3B in bf16 as fallback.
- Seeds 1 and 2 run in parallel on Kaggle; Phototriage shared as a private Kaggle dataset; Kaggle limits (12 h sessions, fp16 on T4) noted.
- GPU plan table and budget rewritten; CLIP fine-tune needs bf16 and batch 16 on 12 GB.

### 2.1 — 27 Nov 2026
- Moved to Markdown (`feasibility_checklist.md`) with a revision table; PDF snapshot `Keepr_Feasibility_Checklist_v2.1.pdf`. The v1 and v2 PDFs are in `archive/` as 1.0 and 2.0.
- **CLIP ViT-B/16 baseline added to the week:** A caches frozen CLIP features on Day 2 and trains a pairwise head on Day 3; full fine-tune only after the decision, if there is 4090 time.
- **Scorecard:** new rows for the CLIP baseline accuracy and the student ÷ CLIP ratio (≥ 0.95 is on track for the new H1). FGAesQ's 0.779 is not used for comparison.
- **Face-head labels section:** CEW, CelebA `Smiling`, head-pose gaze, Laplacian blur on 112×112 crops, CelebA `Eyeglasses` as the occlusion proxy; VLM only if it passes the flip test.
- **Face check set:** B hand-labels ~200 Phototriage face crops (Wed–Thu); A makes the first face pseudo-labels on Wednesday.
- File contracts gain `data/face_labels.csv` and `data/face_check.csv`.

### 2.0 — 27 Nov 2026
- Course-only scope, three roles ([A] GPU lead, [B] data + eval, [C] app), GPU plan, file contracts.

### 1.0 — 27 Nov 2026
- First 7-day checklist (`archive/Keepr_Feasibility_Checklist_v1.0.pdf`).

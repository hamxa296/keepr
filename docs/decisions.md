# Decision log

Critical decisions for Keepr, newest first. Each entry says what we chose, what else we could have done, why we chose this, and what it gives the project. Add an entry whenever a choice changes the plan, the compute setup, or how results are produced.

---

## D48 · Branch consolidation: main is the single final product (15 Dec 2026)

Every remote branch was compared with main file by file. No branch holds a file that main lacks; where a branch differs, main has the newer version (main was rebuilt from these branches on 10 to 14 Dec). So nothing needed merging and no merge commits were added. No online-learning branch exists on GitHub (it stays out, as asked). Checked on main 2a30fa7: app tests pass (node --test, 0 fail) and `next build` succeeds. The old claude/* and video/best-frame branches can be deleted from GitHub; the cloud proxy cannot delete them.

## D47 · App is usable once the scorer loads; face models load in the background; static assets cached a week (14 Dec 2026)

**What.** On the live site the first load pulls about 48 MB (onnxruntime wasm 15 MB, MediaPipe wasm 15 MB, models 18 MB), and the page waited for all of it before "Model ready". Now the page is ready after the 4 MB scorer and the onnxruntime wasm. The eye, face-state and face-ID models keep loading in the background, and if photos arrive first, scoring waits for them and says "Loading the face checks…". `/models`, `/ort` and `/mediapipe` get `Cache-Control: max-age=604800, stale-while-revalidate`, so return visits don't re-download them.

**Options.** Drop the face models (loses the eye check), shrink the runtimes (no smaller official builds), or service-worker caching (more moving parts). Background loading plus HTTP caching keeps every feature.

**Measured** (simulated Pixel 7, 20 Mbps, local production build): cold 7.9 s to ready, face checks ready at 17.3 s (before: everything at about 17 s); warm 5.7 s / 7.3 s. A changed model keeps its name, so a phone can serve a stale one for up to a week.

---

## D46 · Public deployment on Vercel, models bundled as static files (13 Dec 2026)

**What.** The app is live at https://keepr-photos.vercel.app as a static Next.js build on Vercel (hamza's account), deployed with the Vercel CLI from hamza's laptop. All in-browser models (INT8 scorer 4.3 MB, face-state fp32 6.1 MB, face_embed 3.5 MB, face_landmarker 3.8 MB, BlazeFace 0.2 MB, about 18 MB) are committed to `app/public/models/` with `git add -f`, so a fresh build serves them from our own origin. The FP32 scorer and MobileNet (lab pages only) stay out. HEIC/HEIF photos now decode in every browser: `decode()` falls back to heic2any (libheif, loaded only for HEIC) when the browser can't open them.

**Options.** (a) Vercel, (b) GitHub Pages static export, (c) Cloudflare Pages, (d) models on Kaggle/Drive fetched at runtime. Pages can't send the COOP/COEP headers multi-threaded wasm needs; Cloudflare had no login on the laptop; (d) breaks under COEP and adds a moving part.

**Why Vercel.** The laptop was already logged in, Next.js deploys with no config, `next.config.ts` headers (COOP/COEP) are honoured, and 18 MB of static files is well inside the free tier. Photos never leave the browser, so there is no server, storage or privacy cost.

**Checked.** Production build clean, 44 unit tests pass, headless iPhone 13: no sideways scroll, samples group into 5 bursts with Best / Not sure badges. Live check waited on turning off Vercel Deployment Protection.

---

## D45 · Closed-eye flag needs two signals to agree: EAR and the landmarker's blink score (12 Dec 2026)

**What.** A face is flagged "eyes closed" only when both readings of the FaceLandmarker mesh say so: EAR < 0.204 **and** the eyeBlink blendshape (mean of left and right) >= 0.287. Before, EAR alone decided. Code: `app/lib/eyerule.ts` (used by `app/lib/eyes.ts`), 3 unit tests. Check: `python scripts/eye_rule_check.py` -> `results/face_check/eye_rules.json`. No new model, no retraining, no extra run time (the app already asks the landmarker for blendshapes, for the smile score). The scorer and the pick order (D33) are unchanged.

**Why look.** The eye check is the weakest part of the pick (balanced accuracy 0.724 on the 194 hand-labelled faces, D30) and it sits first in the pick order, so a false flag overrides the quality score. On the check set the EAR rule flags 27% of open-eyed smiling faces against 10% of open-eyed non-smiling ones: a smile narrows the lids.

**Results (194 hand-labelled Phototriage faces, 30 closed; both thresholds are the D20 fits on CEW/CelebA, not tuned on this set).**

| rule | flags | truly closed | false flags | closed eyes missed | balanced acc. |
|---|---|---|---|---|---|
| EAR (old) | 56 | 20 | 36 | 10 | 0.724 |
| blink score alone | 56 | 21 | 35 | 9 | 0.743 |
| **EAR and blink (new)** | 46 | 20 | 26 | 10 | **0.754** |
| EAR or blink | 66 | 21 | 45 | 9 | 0.713 |

On the 163 faces sharp enough for the app to check (24 closed): false flags 29 -> 19, closed eyes caught 16 -> 16, balanced accuracy 0.729 -> 0.765. The 10 flags the new rule drops were all open eyes. If dropped flags were as often right as EAR flags in general (36%), ten misses in a row would have a chance of about 1%. On CEW closed-eye faces the new rule still flags 98.4% (EAR 99.6%). The app's closed-eye test photos (painted-shut portrait, near and far) still flag: blink 0.46-0.53, EAR 0.04-0.06.

**Limits.** 30 closed faces is a small set, and the rule was picked after looking at four variants on it, so read this as "a third fewer false flags, no catches lost here", not as a proven gain in general. A third of real closed eyes are still missed and most flags are still false (26 of 46): the eye check stays the weak link, and what it needs is hand-labelled real closed-eye faces (D37). The blink values come from the Python pseudo-label run (whole photo); the app meshes a zoomed crop, as it already did for EAR. Not measured on burst picks: we have no burst set with eye labels.

**Alternatives.** Blink score alone (+0.02, inside the noise: 95% interval -0.02 to +0.07). A smile-dependent EAR threshold (needs fitting on labelled smiling closed-eye faces we do not have). Our own eye model (D37: failed to transfer). Leave it (keeps 10 false flags we can remove for free).

**What it gives us.** Fewer good smiling shots pushed down by a wrong "eyes closed" flag, at no cost in speed or size, with a one-line rule that is easy to defend in the viva.

---

## D44 · Task 4 ablations complete: seeds 0 and 2 rerun with predictions; 288 px is a small hi-pair gain, nothing else moves (11 Dec 2026)

**What.** Qurat's 9 Dec seeds 0 and 2 for B2, 288 px and shared aug committed only `log.csv`, so the report's test column was seed 1 only (D43). We reran those 6 runs on Kaggle (`notebooks/runs/ablate_rerun_*`, code 27f80a0, run names `20261211_*`) and now have test metrics for all 3 seeds. Table: `results/ablations/README.md`, `summary.csv`. Alternative: fetch Qurat's own outputs; not possible overnight (her Kaggle items are private and need the exact ref), and hamza was asleep.

**Results (mean ± sd, 3 seeds; val all / val hi / test hi).** Baseline 0.656 / 0.712 / 0.714. B2 0.646 / 0.704 / 0.693: worse. 288 px 0.658 / 0.731 / 0.736: +1.9 val hi and +2.2 test hi with low seed spread, but no change on val all-pairs, the selection metric. Shared aug 0.662 / 0.724 / 0.729: within noise. Soft labels 0.665 / 0.725 / 0.717, ECE 0.049 (unchanged). Two-teacher KD 0.694 / 0.774 / 0.760 for scale.

**Finding (corrects D43's "all inside noise").** 288 px gives a small but consistent gain on high-agreement pairs. We still don't adopt it: it costs 1.7× training time and 1.3× browser latency, does not move the selection metric, and is a third of the KD gain. It is a candidate to combine with KD in future work. B2 is worse at 1.45× the parameters, which supports staying at B0.

**Reproducibility.** The reruns match Qurat's val logs exactly for B2 and 288 px (same seeds, same best val_acc to 4 decimals); shared aug differs by up to 0.8 points per seed (same mean), so that path is not bit-deterministic.

---

## D43 · Report, model card and viva pack: the report tells the project as a story; ablation table from logs; paired significance; honest AI disclosure (11 Dec 2026)

**What.** Tracker tasks 10–14. `report/keepr_report.tex` (IEEEtran conference, 11 pages, PDF committed), `docs/model_card.md`, `docs/viva_pack.md` (walkthrough, numbers, 44 mock questions), `docs/report_final_pass.md`, `docs/submission_checklist.md`. New result files: `results/ablations/summary.csv` (`scripts/ablation_summary.py`), `results/significance.json` (`scripts/significance.py`); report figures `report/figures/journey.png`, `reliability_final.png` (`scripts/plot_journey.py`, `scripts/plot_reliability_report.py`).

**Structure (hamza, 11 Dec: the professor wants a detailed, journal-style report where the project's journey unfolds).** Sections: requirements → data and protocol → the final model (method) → *the journey*, six steps in the order we ran them (baseline; Qwen logit KD; recipe ablations + CLIP-head teacher; the pre-training insight + teacher probe; two-teacher feature KD; real bursts → known-answer test → damaged-copy fine-tune) → efficiency → robustness → explainability → prototype → discussion. Alternative: the usual "method / results" split, which scatters the failed attempts; rejected because the failures are what justify each choice.

**Ablation table (task 4) from what is in the repo.** Qurat's 9 Dec seeds 0 and 2 (B2, 288 px, shared aug) have only `log.csv`, so the 3-seed column is best-epoch val all-pairs (the `best.pt` selection metric); test hi uses the seeds with predictions (seed 1). Results (val all, mean ± sd): baseline 0.656 ± 0.004, B2 0.646 ± 0.008, 288 px 0.658 ± 0.004, shared aug 0.661 ± 0.011, soft labels 0.665 ± 0.003, two-teacher KD 0.694 ± 0.006. All four recipe factors are inside ~2 sd of the baseline.

**Paired significance (new).** Seed 0 baseline vs seed 0 two-teacher KD on the same pairs: val hi 0.707 → 0.779, 90 vs 44 discordant, exact McNemar p = 9e-5, bootstrap 95 % CI +3.6 to +10.8 pts; test hi (289 strict) 0.699 → 0.747, 41 vs 27, p = 0.11, CI −0.7 to +10.4. **Finding:** a single-seed test comparison on 290 pairs cannot show gains under ~6 pts; it is why we select on val and report 3-seed means. Only one baseline seed has test predictions in the repo, so this is seed 0 only.

**Private data.** No private photo appears anywhere. The wedding-burst diagnosis (aggregate numbers: chance top-1 for every scorer, 87 % ties) is in the report because it motivates step 6; the teammate's gallery result stays in this log only, as decided on 10 Dec.

**AI-use disclosure.** The brief allows AI for boilerplate only, with disclosure. The draft disclosure (report Appendix B) says plainly that Claude wrote most of the code and drafted the documents, and lists what the team did; the team must agree the wording before submission. Alternative (understating the AI use) rejected: misrepresentation risks the whole CCP.

**Baseline on the shifted sets (laptop CPU, 11 Dec; `results/bursts_check/blur_baseline_*.json`, `barat_synth_baseline_*.json`, same 120 photos as D31, checked by reproducing the locked model's 0.813).** Real blur: top-1 0.978 ± 0.002 over 3 seeds (sharp vs defocus 0.989, vs motion 0.987, "Not sure" 6.9 %). Damaged copies: mean 0.849 ± 0.015; over-exposed 0.74, noise 0.82, JPEG q10 0.75, tilt 0.63, motion/defocus/dark 1.00. **Surprise (report it):** the plain baseline is *more* robust than the distilled locked model on over-exposure (0.74 vs 0.53) and noise (0.82 vs 0.52), and less on tilt (0.63 vs 0.86); mean 0.85 vs 0.81. Distillation traded photometric robustness for in-distribution accuracy; the damaged-copy fine-tune recovers it (final 0.95). Cause not isolated. Note: s0e4's T = 1.07 (fitted on val, D27) vs 2.3–2.6 for s1/s2 changes only its "Not sure" rate, not its picks.

**Open.** Contribution lines to be confirmed by each member; ECE is reported as 0.046 (stress re-run, no TTA, T = 1.42) and 0.067 (training-run evaluator, flip TTA, T = 1.38) with both sources named.

---

## D42 · Photographer controls and presets: keep top N, close-call strictness, protect eyes-open shots, rescue (10 Dec 2026)

**Decision.** The review page gets a controls panel (`app/lib/review.ts` `keepsFor`, `PRESETS`). The ranking inside a group never changes; only which photos are kept by default:
- **Always keep top N** (1–5) of every group.
- **Close calls** slider: a runner-up whose faces are as good as the pick's is also kept when its calibrated chance of beating the pick, 1 − σ((s_best − s)/T), is above the slider value (0.10 relaxed … 0.50 strict = never). The default 0.40 is exactly the old "Not sure" rule (P(best) < 0.6), so the default keep set is unchanged (unit test).
- **Never drop a shot where everyone's eyes are open**: keeps every photo whose faces were checked and none is closed, hidden or covered.
- **Rejected tray** with a **Rescue** button per photo. The user's own taps (keep, skip, rescue) are stored as overrides on top of the defaults, so they survive any change of control, level or preset (before, any tap froze the keep set and the slider stopped updating it).
- **Presets**: Casual (= the old behaviour), Wedding (bursts at 0.50, close calls 0.30, protect eyes-open), Sports (looser bursts 0.40, keep top 2, strict close calls 0.45), Conference (Person level, from D41).

**Alternatives.** Retrain or re-weight the ranker per use case (no labelled data per genre, no time); a free-text command box mapped by an LLM (sheet idea 4, stretch; it would only set these same controls); expose raw thresholds (meaningless to a photographer).

**Why.** The worry from the shifted-set results (D31) is "it drops good shots". These controls let the user trade recall for culling without touching the model, and the strictness is stated in the model's own calibrated probability, so it means the same thing in every burst.

**What it gives us.** Sheet ideas 1 and 2 done. Tests: `tests/events.test.mjs` (defaults = old keep set, each control, overrides survive presets); e2e checks keep-top-2, Casual reset, strict close calls, rescue surviving Sports → Wedding. Preset values are hand-set, not tuned on data (say so in the report).

## D41 · Event grouping: EXIF time with a trust check, then Event > Scene > Person > Burst (10 Dec 2026)

**Decision.** Built design D24 (`docs/planning/event_grouping_design.md`) as `app/lib/events.ts`; the old one-level slider became a **Group by: Event · Scene · Person · Burst** picker (burst similarity slider kept at the Burst level).
- **Time**: EXIF `DateTimeOriginal` (+ sub-seconds), then `CreateDate`; never the file's modified date. Read with `exifr` (lite build, header only, first 512 KB). Camera = Make + Model; GPS when present.
- **Trust check** (per camera, then folder): ≥ 70% of photos have a time; a camera whose times are mostly implausible (before 2000 or in the future) or > 50% on one identical stamp is dropped; time-neighbours must look more alike than random pairs (median blended cosine, margin 0.05, only with ≥ 8 timed photos). If it fails, all levels run on content only and the page says why; Event level is disabled.
- **Event**: cut the time-sorted list where a gap > max(15 min, exp(mean + 2 sd of log-gaps in a ±10-gap window)), or GPS jumps > 1 km.
- **Scene**: average linkage where only time-neighbour clusters may merge and a gap costs up to 0.3 similarity (saturating at 10 min); threshold 0.30. Implemented on cluster centroids (mean of unit vectors · mean = average pairwise cosine, so it is exact average linkage at O(d) per pair). Untrusted time: plain average linkage on content, in blocks of 300 for big folders.
- **Person**: identities = greedy clustering of face-ID vectors (D34, cosine ≥ 0.3) inside a scene; someone in ≥ 60% of the scene's photos with faces is *constant*; a photo's subject is its largest *varying* face (≥ 60% of the largest face, so small background guests don't count); a new group starts when the subject changes (by time order; grouped by subject when time is untrusted). Photos with no usable face stay with their neighbours.
- **Burst**: the old D18/D19/D34 clustering at the slider threshold, inside each person group, and never across > 30 s of trusted time.
- **Second camera clock offset** (design's "optional later step", added because the stress test showed it matters): each sampled photo of a non-main camera votes for the offset to the main-camera photo it looks most like; the median of the more confident half is applied if it raises the median similarity to new time-neighbours by ≥ 0.05.

**Changes from the design.** Burst time limit 30 s, not 10 s (posed re-takes a few seconds apart were being split in the design's rule of thumb; 30 s still separates a talk's slides). "Collapsed" = one identical stamp on > 50% of a camera's photos, not "≤ 20 per second": a 20 fps sports burst legitimately puts 20 photos in one second. Pixel-agreement margin 0.05, not 0.1, to avoid false alarms on folders where everything looks alike (one stage all day).

**Alternatives.** See D24 (trust always / ignore time / learned clock classifier; flat clustering / HDBSCAN; re-ID or CLIP crops for people). A separate face-embedding model was not needed: D34's MobileFaceNet already runs per face.

**Evidence.** Unit tests on synthetic folders (`app/tests/events.test.mjs`, 18 tests): conference morning + lunch elsewhere → events and 4 scenes recovered exactly (ARI 1.0); trust check fires on one-stamp, 2/3 stripped, reset-clock and shuffled folders and passes the clean one; a phone with a reset clock is dropped while the main camera stays trusted; prize-giving with a constant dean splits into one group per recipient, with or without time; couple + small background guests does not split; 2,000 photos with 1,280-d embeds: 167 ms structure + 86 ms bursts on the cloud CPU (once per folder, not per photo; per-photo cost is the EXIF read, ~1 ms). E2E: the 21 sample photos with injected shot times (3 scenes in 2 minutes, rocket 3 h later) give 2 events and 4 clean scenes; the same photos with one stamp on every file trigger the time warning and disable Event.

**Synthetic stress test** (`app/scripts/event_stress.mjs` → `results/event_grouping/synthetic_stress.md`; a made-up conference day, 202 photos, 3 events, 5 scenes, 14 person groups, morning and afternoon talks in the same-looking hall): visual only gives Event/Scene/Person ARI 0 / 0.64 / 0.25; + time 1 / 1 / 0.47; + time + faces 1 / 1 / 1. Transfer-stamped, stripped (all or 50%) and shuffled folders all trip the trust check and fall back to the visual-only numbers (never below), with the person split still at 1.0 from faces alone. Phone clock +1 h: before the offset step 0.95 / 0.75 / 0.76, after it 1 / 1 / 1. Synthetic features check the logic, not real-world accuracy.

**Not done / limits.** No hand-labelled real event folders yet (design §4), so there is no real-data ARI; all numbers above are synthetic. Person split depends on faces being found (BlazeFace limits, D10). The offset step needs the cameras to have shot some of the same moments.

## D40 · Explainability: no brightness shortcut, a partial sharpness cue, 5 failure types from Grad-CAM (10 Dec 2026)

**What.** `scripts/explain.py` on the final model (robust_heldout), Phototriage test pairs, Kaggle CPU kernel keepr-explain v3 (commit c43ceda). Outputs in `results/explain/` (shortcut.json, failures.csv, test_cues.csv, cam_failures/, cam_correct/). Grad-CAM = gradient of the per-photo score w.r.t. the last conv map (EffB0 bn2).

**Shortcut check (hi-agree test, n=289, acc 0.768).**

| Cue | "pick the higher" rule acc | model follows cue | model acc when humans follow cue / go against it |
|---|---|---|---|
| Brightness | 0.474 | 0.505 | 0.774 / 0.763 |
| Contrast | 0.446 | 0.532 | 0.830 / 0.719 |
| Sharpness (edge variance) | 0.574 | 0.619 | 0.837 / 0.675 |
| Saturation | 0.592 | 0.574 | 0.784 / 0.746 |

Logistic fit of the model's choice on [human label, brighter, sharper]: coefficients 0.73 / 0.005 / 0.49. **Brightness is not a shortcut** (the D26 brightness worry does not hold for the final model on Phototriage). **Sharpness is a partial shortcut**: it sways the pick even after the human label, and accuracy drops 16 pts when humans prefer the less sharp shot. Caveat: edge variance also measures texture/clutter, not only focus.

**Five failure cases (most confident errors, hi-agree; cause → fix).**
1. *Missed subject* (000556_01_03, 000556_02_03, both p≈0.8 wrong): humans pick the shot showing the bridge; the CAM on that photo is empty, the model rewards open sea/cliff. Cause: no notion of the scene's landmark/subject. Fix: stronger semantic teacher signal (CLIP/SigLIP region features in KD) or a subject-saliency cue.
2. *Framing lost by the centre crop* (003403_01_02, 000819_01_02, 001116_01_02): near-duplicates, near-identical CAMs; the difference humans judge (an extra person at the edge, tighter crop) is partly cut off by Resize(224)+CenterCrop. Fix: letterboxed full-frame input or a wider crop at test time.
3. *Posed big face beats a candid moment* (002952_01_03, p=0.90 wrong): CAM sits on a frontal face with a drawn-on doodle; humans prefer the candid two-person shot. Cause: frontal-face prior, no sense of interaction or edits. Fix: face-state/interaction cues (D33 order covers eyes, not this); flag edited overlays.
4. *Night scenes* (004382_01_02): both photos dark, model prefers clutter over the lit landmark; matches the low-light stress drop (D39). Fix: low-light pairs in training, or abstain ("Not sure") more under low exposure.
5. *Expression/moment* (002560_01_02 eating, 003927_01_03 face half out of frame): weak or background-focused CAMs, the model misses what the person is doing. Fix: face expression heads (smile/eyes from D20) as fusion inputs, as in the app's D33 order.

---

## D39 · Robustness and calibration of the final model: stress curves, OOD "Not sure", reliability (10 Dec 2026)

**What.** `scripts/stress_test.py`, Kaggle keepr-stress v1 (T4, commit d176e2a), Phototriage test pairs. `results/stress/` (stress_metrics.json, stress_curves.csv/.png, reliability_final.png, reliability_bins.csv). T fitted on val = 1.42; "Not sure" = confidence < 0.6 (app rule).

**Calibration (clean test).** acc all 0.673, hi 0.768, ECE 0.046. "Not sure" on 34% of pairs (30% of hi-agree, 40% of low-agree): accuracy 0.758 when it commits vs 0.509 when it abstains, so abstention removes near-coin-flips.

**Both photos damaged (hi-agree acc at strength levels 1→4).** Blur σ1–5: 0.744 → 0.536; low light ×0.7–0.15: 0.737 → 0.588; JPEG q50–5: 0.744 → 0.651; occlusion 5–50%: 0.754 → 0.550. Blur and low light also raise "Not sure" (to 64%), so the model mostly knows it is unsure; occlusion does NOT (Not sure 22–35%, still committing at near-chance) — a calibration gap.

**Photo vs its own damaged copy.** Blur, low light, strong occlusion: 0.96–1.00 at every level. JPEG q50: 0.45 and 5% occlusion 0.64 (mild damage barely changes the score; fine, these are near-invisible). JPEG q10/q5: 0.90/0.97.

**OOD pairs ("Not sure" rate; in-domain reference 34%).** Noise 100%, text pages 100%, both very dark 84%, both heavily blurred 70%, flat colour 60%, gradients 60%. The pairwise confidence catches most junk inputs; flat colours/gradients slip through 40% of the time. Fix if needed: an input check (variance/edge energy) before ranking.

---

## D38 · Best frame from a video: an extra application, beats the phone's middle frame, not yet proven better than "sharpest frame" (10 Dec 2026)

**Why look at video.** The burst results (D30, D31) showed Keepr can't choose between already-good shots, because the choice comes down to taste. Frames of a phone video differ in exactly what Keepr learned from Phototriage: motion blur, half-blinks, mid-movement. So "best frame from a video" is a fair test of the technical-quality claim and a useful feature. It is not in the brief; we treat it as an extension, like task 15.

**Method (`scripts/best_frame.py`).** Sample at most 4 fps and about 30 frames per clip (long clips are sampled more sparsely). Drop near-duplicate neighbours (32×32 grey mean abs diff < 2.0), keeping the sharpest frame of each run, then drop frames whose Laplacian variance is below 0.35 × the clip median (never fewer than 3). Score the rest with the Keepr scorer (hflip TTA) and rank. Baselines: the middle frame (what a phone shows by default) and the sharpest frame (Laplacian variance, no learning). A teammate labelled 24 of their own clips (1.5–73 s, 7–200 candidates each, ties allowed) by renaming their favourite candidate(s) `BEST_`. Clips, frames and labels stay on their laptop; `results/video_best_frame/summary.json` has aggregates only.

| top-1 on 24 clips (chance 0.06, 0.09 counting ties) | exact | within 1 neighbouring candidate | user's pick in Keepr top 3 |
|---|---|---|---|
| Middle frame | 0/24 | 3/24 | |
| Sharpest frame | 7/24 (0.29) | 9/24 | |
| Keepr, locked model (D25) | 12/24 (0.50) | 16/24 | 14/24 |
| **Keepr, final robust_heldout (D31, what the app ships)** | **9/24 (0.38)** | 13/24 | 14/24 |

Paired against "sharpest" (exact McNemar): locked 9 wins vs 4 losses, p = 0.27; final 6 vs 4, p = 0.75. **Keepr is clearly better than chance and than the middle frame, but its lead over the sharpest frame is not significant** with 24 clips. At the locked model's rate it would take about 50–60 clips to prove. The top-2 score margin is the same for hits and misses, so the app does not show "Not sure" for video; it shows the top 3 instead. The final model is weaker here than the locked one (9 vs 12): the robustness fine-tune spreads scores on damaged photos, which may matter less between video frames. One labeller and 24 clips, so this is not separated from noise.

**App (`/video`, linked from the home header).** Same pipeline in the browser (`app/lib/video.ts`, unit-tested in `app/tests/video.test.mjs`). The video is decoded by a `<video>` element and seeked frame by frame, and each frame is scored by the shipped INT8 scorer. Nothing is uploaded. The page shows the Keepr pick, the top 3 (with the D20 closed-eye flag) and every candidate, and saves any frame as a full-resolution JPEG. Checked on a real 12.4 s phone clip: same #1 frame as the Python script (0.41 s vs 0.40 s). The other picks can differ slightly because the browser seeks to slightly different times and runs INT8. Speed: 18–35 s for 30 frames with the browser pane hidden in the background; seeking and full-resolution JPEG encoding dominate, not the model.

**Alternatives.** Scoring every frame (slower, mostly duplicates); a "sharpest frame" rule only (nearly as good on this set, and it can't judge composition); face-first ordering as in the burst pick (D33), left out so that the app does what was evaluated.

**What it gives us.** A positive, honestly bounded application for the report ("Application / extension"), and a feature in the app. Future work: more clips and a second labeller, to settle the comparison with "sharpest".

---

## D37 · Our own face-state CNN (eyes open / smiling / covered): smile ships, eyes and covered do not transfer (10 Dec 2026)

**What.** hamza's professor dislikes off-the-shelf parts, so we trained our own face-state model to replace the D20 rules (EAR >= 0.204 for eyes, MediaPipe smile blendshape >= 0.338). `src/keepr/face_state.py`: MobileNetV3-Small (ImageNet init, 1.52 M params), 112-px **grey** face crop (square on the 478-point mesh box, 1.1x), 3 sigmoid outputs. Data: CEW closed eyes (1,186), CelebA (23,863; Smiling, eyes open = not Narrow_Eyes), and "covered" from synthetic occluders pasted on the fly (hands, sunglasses, masks, patches of other photos; a covered region's own label is dropped). Thresholds fit on a 15% held-out split, never on the hand labels. Kaggle T4, 15 epochs x 11 s. The face detector (BlazeFace + FaceLandmarker) and face-ID (MobileFaceNet) stay pretrained, as fixed components. App wiring is in (`app/lib/eyes.ts`), falls back to the rules when the model file is absent.

**Results** (`results/face_state/report.txt`). Held-out CEW/CelebA: balanced acc eyes 0.994, smile 0.924, covered 0.997. **194 hand-labelled Phototriage faces** (D30):

| head | model bal. acc | model AUC | D20 rule bal. acc |
|---|---|---|---|
| eyes open | **0.578** | 0.664 | 0.724 |
| smiling | 0.801 | **0.908** | 0.831 |
| covered | 0.528 | 0.519 | 0.500 (no rule) |

**Failures (report them).** (1) Eyes: 0.994 in-domain but 0.58 on real photos. The closed class comes from one dataset (CEW) and the open class from another (CelebA), so the net learned "looks like CEW" rather than "lids shut", despite grey input and low-res augmentation. The EAR rule, being geometric, transfers better. (2) Covered: synthetic pastes are trivially easy (0.997) and do not look like real covers; our hand labels also count hair and glasses glare as covered, which no paste mimics. (3) Weights-only INT8 moved outputs by up to 0.14 (fp32 3e-6), too much for 0.8-ish thresholds on this small net; the scorer's INT8 (D12) was fine.

**What worked.** Smile ranks faces well (AUC 0.91); the val-fit threshold sits a little worse than the rule's on this set.

**Alternatives.** A head on the EffB0 scorer (sees the whole photo at 224 px, faces are tiny; a second pass per face is slow); fine-tuning MediaPipe's blendshape net (not trainable from the web, still theirs); a public occluded-face set (none we found matches party/portrait photos and has eye labels).

**Why.** Own, small (1.6 MB), fast per face, and the hand-labelled check keeps it honest: a 0.99 val score would have looked like success without it.

**Round 2 and what ships (hamza chose "round 2 for eyes, ship smile", 10 Dec).** Added 1,939 real Phototriage faces with *confident* rule labels (EAR < 0.16 closed, > 0.26 open; smile score > 0.6 / < 0.1; cut-offs fixed before any check-set look; every photo holding a check-set face excluded). Check set (`results/face_state/report_r2.txt`): eyes 0.589 bal. acc (rule 0.724), smile **0.827** (rule 0.831, AUC 0.909), covered 0.529. The net now agrees with the rule on held-out real faces (0.95) yet still misses the hand labels, so the rule's confident cases are not where it is wrong; eyes need human-labelled real closed-eye faces we do not have. **Shipped:** smile from our model (ties the rule, and it is ours); eyes and covered stay on the D20 rules (`app/public/models/face_state.json` "use": ["smile"]). FP32 file (6.1 MB): weights-only INT8 drifted 0.096 and dynamic INT8 0.599 on this small net. Next step if time allows: a few hundred hand-labelled real closed-eye faces.

---

## D36 · Per-photo speed: face finding cut from ~1 s to ~20 ms on burst shots; warm-up; speed shown per stage (10 Dec 2026)

**What.** hamza saw "100+ ms per photo". Profiled per stage in the cloud container (headless Chromium, 4 shared cores, so absolute numbers are noisy and slower than his laptop). The number the app showed was the scorer only (resize + EffB0), averaged over all photos including the cold first one; the D35 face checks were not even in it. Findings and changes:
1. **Cold start.** The first scorer run cost 542 ms (one-off set-up), which inflated the average. Now every model runs once on a blank input at load (`warmUp`): first photo 130 ms. The app now shows **medians**, split as "model" and "face checks".
2. **Face finding was the real cost:** 730–1400 ms per photo (≈115 BlazeFace calls at ~8 ms each). Now (a) zoom levels stop at the first level that finds a face, (b) tiles are drawn at BlazeFace's own 128 px input from a 1024 px copy, and (c) each photo first looks where the faces were in the previous photo (burst shots look alike) and only searches everywhere if that finds fewer faces. Result: 6–32 ms on later shots of a burst and on photos with a big face; 400–500 ms on the first shot of a small-face burst; ~1 s on a no-face photo after a photo with faces (the full search has to rule out small faces).
3. **Per face:** mesh + eye/smile/blur ~40–60 ms, face-ID ~30–60 ms (cloud). Median face checks on a 1-face burst: ~95–105 ms per photo.
4. Tried and rejected: feeding the scorer the 1024 px copy. It changed scores by up to 0.15 and saved no time (the shrink costs what the direct resize did), so the scorer keeps the exact export preprocessing (D12).

**Scorer speed.** Its code path is unchanged: 46–150 ms warm in the noisy cloud container; on hamza's laptop it measured 63 ms (D12) and should be re-read from the app's new "model" figure. The ≤100 ms brief target applies to the model; the face checks are an extra stage, reported separately.

**Alternatives.** Running face checks in a worker in parallel with the scorer (same CPU total, messier timing); skipping face checks on near-duplicate no-face shots (the scorer embed is too quality-sensitive to tell "same scene": demo cats 0.34–0.94); BlazeFace full-range (not packaged for MediaPipe Tasks web).

**Why.** Keep every face checked (hamza's requirement) while paying for the full search only when a burst starts or the faces move.

---

## D35 · Face checks find small faces: tiled BlazeFace, then each face meshed on a full-resolution zoom (10 Dec 2026)

**What.** hamza ran D33/D34 on a certificate-ceremony folder (full-body shots, presenter + changing recipient) and saw no change: 14 photos of different recipients in one burst, no face tags at all. Cause: the FaceLandmarker's own detector, run on the whole photo at 1280 px, found **no faces**, so both face rules had nothing to work with. Reproduced in the cloud by shrinking the test portrait into a 4000×3000 frame (face ~5–7% of the short side): 0 faces before, 1 face after. Fix (`app/lib/eyes.ts`, `app/lib/facedetect.ts`): find faces with BlazeFace on the whole photo plus overlapping tiles (½, ¼, ⅙ of the short side, the /faces page method from D10, now shared), then cut each face out of the full-resolution photo with 2.2× context, mesh it at 256 px, and run the eye / smile / blur / face-ID checks on that. Faces narrower than 40 px in the original, or under 40% of the largest face's width (bystanders), are not judged. Sharpness is still read from the original pixels with one resample to 112 px, so D20's threshold keeps its meaning (demo shots: same blurry/sharp calls as before).

**Check.** Same person after the change: shrunk portrait vs original 0.997 face-ID cosine; demo/e2e results unchanged; new e2e case with the open/closed portrait shrunk into a 2400×1800 frame picks the open one. Cost: about 0.3–0.5 s more per photo in the cloud container (≈45–115 BlazeFace runs per photo).

**Alternatives.** Run the landmarker on tiles directly (slower: the landmarker is ~10× BlazeFace per call); the full-range BlazeFace model (meant for far faces, but not offered by MediaPipe Tasks for the web as a packaged model).

**Why.** "Detect all faces and check each one" was hamza's requirement, and stage, group and full-body shots are exactly where small faces are the norm.

---

## D34 · Bursts split by person: pretrained face-ID (MobileFaceNet), no retraining (10 Dec 2026)

**What.** Burst grouping (`app/lib/bursts.ts`) now refuses to put two photos in one burst when both have faces and the photo with fewer faces shows someone who is not in the other. Every sharp face found by the FaceLandmarker is aligned to the ArcFace 112×112 template from 5 mesh points (iris centres, nose tip, mouth corners) and embedded by InsightFace MobileFaceNet `w600k_mbf` (ArcFace loss, WebFace600K, INT8 weights 3.5 MB, FP32 vs INT8 cosine ≥ 0.995), all in the browser (`app/lib/faceid.ts`). Two faces are the same person at cosine ≥ 0.3. Such pairs are a hard cannot-link in the average-linkage clustering, so the split holds at every slider setting. A person turning away or walking in does not split; a new or swapped person does (the presenter-stays, recipient-changes case from D24). Model fetched by `app/scripts/get_face_model.py` (not committed: licence is non-commercial research only); without it the app groups as before.

**Check (cloud, sample photos only).** Same person (Eileen Collins demo shots, open/closed-eye copies): cosine 0.82–0.99 on sharp shots, but 0.37–0.55 on the blurred copies, near the cut-off. So blurred faces get no embedding (no opinion) rather than risk false splits. Sample-photo grouping and all e2e checks unchanged. **Not yet measured on different people**: the cloud has no multi-person photos, so the 0.3 cut-off is the usual ArcFace verification range, not tuned here; check on gallery bursts on the laptop (scores only leave it).

**Alternatives.** (a) The D24 full level-3 design (constant vs varying roles per scene, time order): needs the event/scene levels first; too much for 13 Dec. (b) Re-use the scorer embed or CLIP on face crops: trained for quality / semantics, not identity (D24 table). (c) Person re-ID on body crops (OSNet): heavier, confused by matching outfits. (d) Train our own face-ID head: no time, no identity labels.

**Why.** hamza saw different people in the same spot merged even at the strictest slider, because the scene features barely change when only the face does. A pretrained face-recognition net is the cheapest strong identity signal, needs no training, and the rule fits in one sentence. Face embeddings are biometric data: they stay in browser memory and are never saved or sent.

---

## D33 · Burst pick puts faces first: closed eyes and hidden faces, then blur, then smiles, then image quality (10 Dec 2026)

**What.** In the app, each burst is now ordered by a fixed list of keys (`app/lib/review.ts`): (1) bad faces = faces with eyes closed + faces hidden, where hidden = how many fewer checkable faces this photo shows than the burst's best shot (someone covered, turned away or out of frame); (2) fewer blurred faces; (3) more smiles; (4) the EffB0 scorer's image-quality score. Every face MediaPipe FaceLandmarker finds (up to 10, at least 48 px wide in the 1280-px image) is checked: eyes from EAR >= 0.204, smile from the mouthSmile blendshapes >= 0.3378 (both thresholds from D20, fit on CEW/CelebA), blur from Laplacian variance < 116.8. If every shot has a closed eye, the one with the fewest wins. When the top two differ on faces the verdict is Best with no Not sure; when they tie on faces the calibrated quality gap decides as before. Each thumbnail shows its problems (e.g. "Eyes closed ×2 · 1 face hidden") and the burst says when faces decided the pick. No retraining; the scorer is unchanged.

**Alternatives.** (a) A weighted sum, score − w·closed: needs w tuned on labelled bursts we don't have, and a big enough quality gap can still let a blink win, which is what hamza objected to. (b) Train face-state heads into the scorer: no time before 13 Dec and no burst-level face labels. (c) A per-face occlusion classifier (hand/mask over the face): no labelled occlusion set; the landmarker meshes covered faces anyway. (d) Keep the closed-eye flag only (the old behaviour).

**Why.** People reject a shot with closed eyes no matter how sharp it is, so a strict order matches the user's rule exactly and is explainable in one sentence for the report. Counting hidden faces against the burst's best shot stops a photo from looking "clean" just because the person who blinked is covered, and gives a covered-face signal with no new model.

**Limits (report them).** The face checks are the D30 pseudo-label quality (eyes ~0.76, smile ~0.79 on 194 hand labels), so a wrong closed-eye call can now move the pick. A hand over the mouth or sunglasses is not caught (only fully hidden faces). Faces under 48 px are ignored. Smile only breaks ties, since a neutral face is not a mistake. Not yet scored on the gallery bursts.

**What it gives us.** The pick now does what a person does first: check everyone's eyes and faces, then look at overall quality. Unit tests cover the rules (`app/tests/review.test.mjs`); the e2e test checks the open-eyes copy wins over the closed one.

---

## D32 · Pareto plot: accuracy vs params and CPU latency for 25 designs (10 Dec 2026)

**What.** `python -m keepr.pareto time|plot` → `results/pareto/` (pareto.png, pareto_table.csv, latency.csv). Y = test high-agreement pair accuracy copied from results/ (source per row). Latency = median ms/photo, batch 1, fp32 PyTorch CPU, 4 threads, random weights, timed on hamza's laptop (Intel, Win 11, torch 2.14.1). Ensembles cost the sum of their members.

**Result.** Pareto-optimal on both axes: final EffB0 robust model (5.3M, 47 ms, 0.769), ensemble of KD seeds 0+2 (10.6M, 94 ms, 0.775), MobileCLIP2-S0 + two-teacher KD (11.4M, 132 ms, 0.783), 3-seed + MobileCLIP2 ensemble (27M, 273 ms, 0.786), frozen CLIP-B/16 + MLP (86M, 355 ms, 0.806). Under the 10M budget the final model dominates every other design; all EffB0/EffB2 fine-tune variants, TinyCLIP and the other KD students are dominated. Going from the final model to MobileCLIP2 KD buys +1.4 pts for 2.8× latency.

**Caveats.** Many rows are single seeds (marked "s1"). Params use the 5.3M figure used throughout this log; the deployed scorer without the ImageNet classifier is 4.0M. Browser INT8 latency of the shipped model is separate (63 ms, app).

**Alternatives.** A table only (harder to read the trade-off); FLOPs instead of latency (does not reflect real speed on CPU); timing in the browser (only the final model is exported to ONNX).

---

## D31 · Phone-burst failure was the test, not the model; fair burst test; in-domain synthetic-miss adaptation (9 Dec 2026)

**Question.** The locked model (EffB0 two-teacher KD s0) scored at chance on the teammate's gallery bursts (top-1 7/30, pairwise 0.577) and on hamza's wedding bursts. hamza's hypothesis: Phototriage pairs differ in quality, while phone/wedding bursts are already clean (near-ties), so top-1 is the wrong test. Everything below runs on hamza's laptop; the wedding photos never leave it (features, labels and checkpoints trained on them stay in `%USERPROFILE%/keepr_private`, only aggregates are committed).

**Diagnosis (`scripts/burst_diag.py`, `results/bursts_check/barat_diag.json`).** 34 wedding bursts with a clear pick (dev 11 + set 23), 129 photos:

| Scorer | top-1 (chance 0.31) | pairwise |
|---|---|---|
| Locked student | 0.265 | 0.495 |
| CLIP-L + SigLIP2 MLP head (Phototriage val all 0.736, the 0.833 hi-agree teacher) | 0.235 | 0.389 |
| SigLIP2 head | 0.324 | 0.484 |
| MobileCLIP2-S0 frozen | 0.294 | 0.484 |
| Brightness / sharpness only | 0.324 / 0.294 | 0.474 / 0.463 |
| Random | 0.294 | 0.505 |

Every scorer, including the strongest teacher, is at chance, so the labels in these bursts are not predictable from photo quality: they are near-ties. Brightness is not the cause (the student's pick is the brightest shot in 21% of bursts vs a 32% base rate). Teacher distillation onto phone photos is therefore pointless.

**hamza's pair labels (`scripts/label_pairs.py`, local page).** All 533 within-burst pairs of 362 unlabelled wedding bursts: 46 clear, 364 tie, 129 skipped. **87% of usable pairs are ties**, confirming the hypothesis. Locked model (`scripts/eval_pair_labels.py`, T = 0.781, app rule "Not sure" below 0.6): clear pairs 0.609 (n = 46, ±0.14), says "Not sure" on 89.7% of 358 ties. The fair scorer (`score_bursts.py` now takes `_allgood` bursts): "Not sure" on 18/19 all-good dev bursts.

**Synthetic-miss test (`scripts/synthetic_misses.py`).** Known ground truth: each of 120 held-out wedding photos vs a damaged copy of itself. Locked model: motion blur 1.00, defocus 1.00, dark 1.00, **overexposed 0.53, noise 0.52**, JPEG q10 0.79, 12° tilt 0.86 (mean 0.81). So the model does catch real misses on phone photos; the D26 brightness bias and noise are its real gaps.

**Decision: in-domain adaptation (`scripts/adapt_bursts.py`, laptop CPU, about 5 min/epoch).** Fine-tune the locked student on wedding photos only: hand clear pairs (BT target 1/0), ties (soft target 0.5, weight 0.5, to keep "Not sure"), and one synthetic clean-vs-damaged pair per train photo (RankIQA idea: a photo beats its own damaged copy; random damage type and strength). BatchNorm frozen, L2-SP anchor to the locked weights (1e-2), lr 2e-5, independent phone augmentation (JPEG 35–90, ±15% exposure). Split by burst: 25% of labelled bursts for val; the 34 BEST_ bursts and their 120 photos are test only.

| | wedding bursts pairwise | clear val pairs (n=17) | ties "Not sure" (n=86) | synthetic mean | overexposed | noise | JPEG |
|---|---|---|---|---|---|---|---|
| Locked | 0.484 | 0.706 | 0.884 | 0.813 | 0.525 | 0.517 | 0.792 |
| Run 1 (all damage types), epoch 3 | 0.526 | 0.588 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 |
| Run 2 (**no noise / JPEG in training**), epoch 1 | 0.526 | 0.529 | 0.663 | 0.988 | 1.000 | **1.000** | **0.917** |

Run 2 is the honesty check: damage types never seen in training still improve (noise 0.52 → 1.00, JPEG 0.79 → 0.92), so the gain is not just memorising the generator. Wedding-burst numbers stay at noise level (n = 34, near-ties), as expected. "Not sure" on ties drops because scores spread out; the temperature is re-fitted on Phototriage val before export. Phototriage val/test of run 1: Kaggle `keepr-adapt-eval` (pending).

**Phototriage check of the wedding-only model (Kaggle CPU `keepr-adapt-eval-cpu`, official evaluator).** Val hi 0.779 → 0.754, val all 0.700 → 0.669, test hi 0.745 → 0.734. It forgets Phototriage (the wedding pairs are mostly ties, i.e. noise), so it is not shipped.

**Option A: robustness fine-tune on Phototriage itself (`scripts/adapt_phototriage.py`, Kaggle T4 `keepr-robust`, commit e57aef5).** Start from the locked model; each step = 16 Phototriage train pairs + 16 synthetic clean-vs-damaged pairs from Phototriage train photos; same BN freeze / L2-SP / lr 2e-5; 1,500 steps, eval every 250. No private data in training; wedding photos are test only. **Selection rule, fixed before any phone result:** among eval steps with val all-pairs within 1 pt of step 0, take the best val_syn (clean-over-damaged accuracy on 300 Phototriage *val* photos). A first run selected by "beat step-0 val all", which can never happen because the locked checkpoint is already the val optimum, so it saved nothing (failure, fixed). Two variants: all 7 damage kinds, and a held-out variant without noise/JPEG.

| (official evaluator; T refit on val) | val hi | val all | test hi | test all | wedding synthetic mean | overexp. | noise | JPEG q10 | ties "Not sure" | 46 clear pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| Locked | 0.779 | 0.700 | 0.745 | 0.644 | 0.813 | 0.53 | 0.52 | 0.79 | 0.90 | 0.61 |
| robust_heldout (step 250 of 1,500) | 0.784 | 0.700 | 0.769 | 0.677 | 0.950 | 1.00 | 0.97 | 0.68 | 0.94 | 0.63 |
| robust_all (step 1,500) | 0.773 | 0.678 | 0.772 | 0.667 | 0.999 | 1.00 | 1.00 | 0.99 | 0.93 | 0.59 |

The internal 256-px eval in the training script and the official evaluator (full-size decode) differ by up to 1.5 pts on val all (robust_all step 1,500: 0.693 vs 0.678); the rule is applied with the official numbers, so robust_all at 1,500 fails it. Its step 250 was within the margin internally (val all 0.700, val_syn 0.973), so it was re-run stopped there (`keepr-robust250`): official val hi 0.771, val all 0.686 (−1.4, fails the rule), test hi 0.769, test all 0.683, wedding synthetic 0.992 (JPEG q10 0.95).

**Final model: robust_heldout** (`20261210_effb0_robust_s0_best.pt`, private Kaggle dataset `hamxa296/keepr-final-robust`; T = 1.383 refit on val). It is the only variant that passes the pre-set rule with the official evaluator, matches or beats the locked model on every Phototriage number (val hi +0.5, val all ±0, test hi +2.4, test all +3.3; test ECE 0.067 raw), raises the wedding synthetic-miss mean from 0.81 to 0.95 and "Not sure" on hamza's ties from 0.90 to 0.94. Its known gap is extreme JPEG (q10: 0.68 vs 0.79 locked), a damage kind it never trained on; ordinary messenger recompression is much milder. robust_all / robust_all250 are reported as ablations (more robust, −1.4 to −2.2 val all). Exported for the app (`python -m keepr.export`; INT8-weights 4.3 MB). Metrics: `results/robust/`. One seed only: the 3-seed headline (D25) stays the locked model's; this is a robustness fine-tune of seed 0. The teammate's gallery set is scored once with this checkpoint, using the `_allgood` protocol.

**Public real-blur row (`scripts/blur_bursts.py`, Kaggle `kwentar/blur-dataset`, 10 Dec).** 350 scenes, each shot sharp, defocused and motion-blurred with a real phone (264) or camera (86), used as 3-shot bursts whose keeper is the sharp shot (chance 0.33). Locked: top-1 0.997, sharp-vs-defocus 0.997, sharp-vs-motion 1.000, "Not sure" on 0.9%. Final: identical top-1/pairwise, "Not sure" on 0.6%. Real blur is a solved case for both models (ceiling), so this row confirms the D31 synthetic result on real optics but cannot separate the two models; the differences show only on overexposure, noise and compression (synthetic test) and on Phototriage test.

**Shifted test (task 6), scored once with the final model (10 Dec).** The teammate's own phone-gallery bursts (30 bursts, 26 posed / 4 candid; photos stay on her machine, `results/bursts_check/teammate_shifted_final.json`), final model, T = 1.383. No burst was marked `_allgood`, so all 30 count as having a single right answer even though she judged most shots acceptable.

| Model | top-1 (chance 0.32) | pairwise (78 pairs) | answered ("sure") | top-1 when answered |
|---|---|---|---|---|
| Locked (8 Dec, same set) | 7/30 = 0.23 | 0.577 | — | — |
| **Final** | **9/30 = 0.30** | **0.615** | 12/30 | 0.33 |

Posed 8/26 (pairwise 0.603), candid 1/4 (0.70). Pairwise is above 0.5 (about 2 SE on 78 non-independent pairs), top-1 is at chance. Reading: like the wedding sets, these bursts are mostly near-ties (her own description: "almost perfect"), so top-1 cannot be high for any scorer (D31 diagnosis: even the 0.83 teacher and random are at chance on such bursts). The model said "Not sure" on 18 of 30, which is the intended behaviour for near-ties. No tuning was done on this set; it was scored once.

**Report-facing shifted sets (hamza's decision, 10 Dec).** The report's shifted-test section uses (1) the public real-blur burst set (350 scenes, top-1 0.997 for the final model) and (2) the damaged-copy test on real phone photos (mean 0.95; overexposure 1.00, noise 0.97 never trained on). The teammate's gallery result above is kept in this log only, not in the report: with no bursts marked `_allgood`, its near-tie bursts have no single correct answer, so top-1 there does not measure the model (D31 diagnosis).

**Alternatives.** Teacher pseudo-labels on the 362 bursts (teacher at chance there); more hand labels (87% would be ties); MobileCLIP2 KD on wedding dev (same problem); face-aware fusion (eyes/smile 0.76–0.79 heads, but the wedding labels can't measure it).

**What it gives us.** A test that can actually fail (known-answer damage), a measured fix for the D26 brightness bias, and a fair protocol for the teammate's single final rerun: mark all-good bursts, report pairwise and "Not sure" alongside top-1.

---

## D30 · Face-head pseudo-labels checked against 200 hand labels; first shifted-burst scores (8 Dec 2026)

**What.** hamza hand-labelled 200 Phototriage face crops (`results/face_check/face_check.csv`, 6 not-a-face removed, n=194). `python -m keepr.face_check score` vs the pseudo-labels: eyes_open acc 0.763 (balanced 0.724), smile 0.789 (0.831), gaze_camera 0.680 (0.710), sharp 0.680 (0.590); occluded human rate 0.22. Separately, the final EffB0 checkpoint scored on 30 private wedding bursts (labelled on the laptop, photos never leave it, `scripts/score_bursts.py`): top-1 11/30 (chance ~0.27), posed 9/22, candid 2/8, pairwise 0.551. A dev-tuned ranker+sharpness blend did not help (10/30). hamza judged the wedding set too uniform (most shots good, near-ties), so it is a preliminary check only; gallery bursts with real misses replace it.

**Alternatives.** Trust the pseudo-labels without a check, or report only the wedding-set numbers.

**Why.** The brief needs a measured face-head accuracy, and near-tie bursts make top-1 scoring noisy.

**What it gives us.** Eyes/smile are usable as fusion cues (~0.76–0.79); the sharpness pseudo-label is weak (balanced 0.59) and should get low weight or be re-derived.

---

## D29 · Requirements spec as a ranked target table; macro F1/recall as a side-bias check; reproducibility via a Kaggle re-eval (6 Dec 2026)

**What.** Tracker tasks #2 and #3 (Checkpoint 1). (a) `docs/requirements.md`: 6 stakeholders, 10 ranked targets (R1–R10) each tied to a metric in `results/`, and the mapping of macro recall / macro F1 to the pairwise task. Each pair is two classes (A better / B better); `keepr.evaluate` now writes `macro_f1_*` and `macro_recall_*` to every `metrics.json`. "Not sure" is reported separately as coverage versus accuracy. (b) Reproducibility: `notebooks/runs/repro` is a fresh-clone Kaggle kernel. It reruns the locked checkpoint's predictions (`train.py --predict-from`, `train.feat_kd=null` so no teacher weights are downloaded), re-evaluates, and compares against the locked `metrics.json` with `scripts/repro_check.py` (tolerance ±0.005). It also saves `pip freeze`; `requirements.txt` is pinned from that freeze, so the pins are the environment that produced the numbers.

**Alternatives.** Spec: a full IEEE-830 SRS (too long for its value here) or user stories (no measurable targets). Macro metrics: report them as the headline, or skip them. Neither works: the headline must stay high-agreement accuracy for comparability with Phototriage papers, and the brief asks for them. Repro: Docker or conda env files (heavy on Kaggle and the laptop), or a laptop CPU re-eval. The laptop has no Phototriage images, and GPU/AMP numerics match the original run better.

**Results.** Locked model (EffB0 two-teacher KD s0), test high-agreement: accuracy 0.745, macro F1 0.745, macro recall 0.745. Test all pairs: 0.644 / 0.644 / 0.645. Val gaps are at most 0.003. So the student shows no position bias, even though the Qwen teacher had one. Misses recorded in the spec: H1 ratio 0.94 versus the 0.95 target (R6); R7 and R8 pending. The abstain threshold (0.6) is still provisional.

**What it gives us.** Targets the report's evaluation section can be checked against, an answer to "why macro F1 on a pairwise task", and a one-command proof that the headline numbers regenerate.

---

## D28 · AI341 deadline moved from 18 Dec to 13 Dec 2026; checkpoints compressed (6 Dec 2026)

**What.** The final submission is now due **Sun 13 Dec 2026** (hamza, 6 Dec), five days earlier than planned. The final phase tracker's checkpoints move from 6 / 12 / 15 / 18 Dec to **6 / 9 / 11 / 13 Dec**: Checkpoint 1 stays Sun 6 Dec, Checkpoint 2 (ablations, robustness, shifted set, face check, explainability, Pareto) is now Wed 9 Dec, Checkpoint 3 (model card, report draft) Fri 11 Dec, Final (report pass, viva prep, submit) Sun 13 Dec. Task list, owners and order are unchanged.

**Alternatives.** Drop tasks to keep the old spacing, or keep the old checkpoints and squeeze everything into the last days. We kept all 15 tasks and spread the cut evenly so dependencies (After #) still line up; the optional event-grouping add-on (task 15) is the first to drop if time runs out.

**What it gives us.** One schedule that matches the real deadline. Updated: the tracker sheet, README, roadmap (1.5), CHANGELOG, phone-set protocol (1.1), event-grouping design. Older entries that say "12 Dec checkpoint" (D22 and others) are kept as written; that checkpoint is now 9 Dec.

---

## D27 · Baseline seed 0 replaced by a 4-epoch rerun: all 3 baseline seeds now use the same recipe (5 Dec 2026)

**What.** Seed 0 of the EfficientNet-B0 baseline was a 10-epoch run (D9), while seeds 1 and 2 ran for 4 epochs. Qurat reran seed 0 at 4 epochs (`20261204_effb0_s0e4`, Kaggle, commit d69caa5, best epoch 0). hamza approved swapping it in (5 Dec). The checkpoint, log, preds and eval files are in `results/baseline_effb0/20261204_effb0_s0e4/`. The old 10-epoch seed 0 stays in the repo and the results sheet, marked as superseded.

| Baseline seed | val all | val hi | test all | test hi | test ECE raw → T (T) | acc@80 (test) |
|---|---|---|---|---|---|---|
| seed 0, 10 epochs (old) | 0.673 | 0.735 | 0.656 | 0.745 | 0.070 → 0.054 (1.49) | 0.677 |
| **seed 0, 4 epochs (new)** | 0.651 | 0.707 | 0.636 | 0.697 | 0.042 → 0.035 (1.07) | 0.664 |
| seed 1, 4 epochs | 0.657 | 0.720 | 0.642 | 0.710 | 0.140 → 0.079 (2.27) | 0.661 |
| seed 2, 4 epochs | 0.658 | 0.709 | 0.644 | 0.734 | 0.141 → 0.050 (2.59) | 0.677 |
| **3 seeds, old (with the 10-epoch seed 0)** | 0.663 ± 0.009 | 0.721 ± 0.013 | 0.647 ± 0.008 | 0.730 ± 0.018 | 0.117 → 0.061 | 0.672 |
| **3 seeds, new (all 4 epochs)** | **0.656 ± 0.004** | **0.712 ± 0.007** | **0.640 ± 0.004** | **0.714 ± 0.019** | 0.108 → 0.055 | 0.667 |

**Effect on the headline numbers.** The baseline gets about 1 point weaker on val and 1.6 points weaker on test hi, so the D25 gains get larger. Final student (D25, 3 seeds): val hi 0.774, test hi 0.760, val all 0.694, test all 0.657.

| | Baseline (new) | Final | Gain | Relative error cut |
|---|---|---|---|---|
| val hi-agree | 0.712 | 0.774 | +6.2 pts | 21% (0.288 → 0.226) |
| test hi-agree | 0.714 | 0.760 | +4.6 pts | 16% (0.286 → 0.240) |
| val all pairs | 0.656 | 0.694 | +3.9 pts | 11% (0.345 → 0.306) |
| test all pairs | 0.640 | 0.657 | +1.7 pts | 5% |

- The final student closes 51% of the gap between the baseline and the frozen two-teacher upper bound (val hi 0.712 → 0.833).
- **H1 does not change**, because it compares the student with the frozen CLIP-B/16 head (0.806 test hi) and not with the baseline: 0.760 / 0.806 = **94.3%** (needs 95%). The baseline student was at 0.714 / 0.806 = 88.6% (previously 90.6%).
- **Caveat: TTA.** The final student is scored with flip TTA and the baseline seeds are not. TTA was worth +0.00 to +0.01 in the probe, so up to ~1 point of each gain may come from TTA rather than distillation. An eval-only Kaggle job that re-scores the 3 baseline checkpoints with TTA is ready (`scripts/r3_jobs.sh base_eval`, `python -m keepr.train --predict-from`) but has not been run.
- The 4-epoch seed 0 is better calibrated than seeds 1 and 2 (T 1.07 vs 2.3–2.6). It peaked at epoch 0, before the overconfidence that later epochs add.
- Earlier entries (D14–D23) compared runs against the old mean (0.730 test hi). Their conclusions ("no gain over the baseline") still hold against the new mean, which is lower but well within those runs' seed noise.

---

## D26 · Demo-ready app: the main page is the product, easy model swap, closed-eye flag, tests (5 Dec 2026)

**What.** `/` is now the app: drop photos or a folder (or "Try sample photos"), each photo is scored once, grouped into bursts with the D19 settings, and each burst shows **Best** or **Not sure** (both of the top two). Photos are kept or skipped with a tap (Best kept by default, both on a toss-up), and the kept originals download as one zip (fflate, store only). onnxruntime runs in its own worker (`env.wasm.proxy`), so the page stays responsive on big folders; there is a progress bar with live ms/photo and a cancel. `/bursts` is folded into `/`; the feasibility pages moved under `/lab`.

**Model swap (the final model is not locked yet).** The app loads the file `keepr_scorer.json` names under `files.int8_weights`, with that file's size, temperature and now also `mean`/`std`. `python -m keepr.export` writes `mean`/`std` from the checkpoint's `data.norm`, so a CLIP-style student (norm `clip` or `unit`) also gets the right preprocessing. Swapping in the two-teacher EfficientNet-B0 is one command: `python -m keepr.export --ckpt <run>/best.pt` (with its `metrics.json` next to it for T). No app code changes. Re-exporting seed 0 gives a byte-identical INT8 file.

**Closed-eye flag.** MediaPipe FaceLandmarker in the browser, same method and threshold as the face pseudo-labels (D20): EAR from the 6-point eye landmarks, open if ≥ 0.204. It flags the photo, and when the top photo has closed eyes and another one in the burst has all eyes open, the burst says so. It does not change the ranking (the scorer has no face head yet). **Failure found and fixed:** blurred faces give a low EAR too (motion-blurred astronaut 0.139, defocused 0.198, sharp 0.316), so the first version flagged 2 blurred sample photos as "eyes closed". Faces whose 112-px crop has Laplacian variance < 116.8 (the D20 "sharp" threshold) are now skipped instead (sample set: blurred 52 and 9, sharp 139–562). The Python pseudo-labels in D20 have the same weakness: a low EAR on a blurred face is not a closed eye. Closed-eye detection itself was only checked on one painted-shut test photo (EAR 0.046), not on real closed eyes; B's face check set is the real test.

**Sample photos.** 21 small JPEGs in `app/public/demo/` (scikit-image samples, public domain / CC0, credits in its README), so the demo works without anyone's photos. Shots: clean, motion blur, dark, defocus, low contrast, and one near-identical twin (cat) to show a real toss-up. **Finding:** the D18 set's 5th shot (bright + noisy) was preferred by the model in 3 of 4 scenes, and a brightness sweep shows the scorer prefers brighter photos even when blown out (astronaut: 3.49 clean, 4.23 at 1.35× brightness, 3.95 at 1.9×; same pattern on all 4 scenes). That is a model bias for the report's limitations. The demo set uses low contrast instead, which the model ranks correctly. Choosing a variant the model handles is a presentation choice, said here so it is not mistaken for evidence.

**Tests.** `npm test`: 7 unit tests (grouping, no chaining with average linkage, colour-only fallback, verdicts, default keeps). `node tests/e2e.mjs`: full run on the sample photos in headless Chromium. Checks: no burst mixes two scenes (5 groups: the D19 defaults split the rocket scene into clean-ish 3 + blurred 2), a blurred shot never beats the clean one, no false eye flags, keep/skip counter, zip name, strict slider, closed-eye fixture flagged, phone layout, Lab loads, no console errors. All pass. Screenshots: `docs/figures/app/home.png`, `review.png`, `review_phone.png`, `eyes.png`.

**Speed.** Sample set: 2.6–2.9 s wall clock for 21 photos in the cloud browser, including the eye check. Model-only ms/photo is shown on the page; the headline stays 63.2 ms/photo on hamza's laptop (D12).

**Alternatives.** A separate Web Worker of our own for the whole pipeline (more code; the ORT proxy already moves the heavy part off the page). Re-ranking by the eye flag (no evaluation of that rule yet, and it would hide what the model itself thinks). A server (breaks the on-device claim).


**Update (5 Dec, evening): redesign after hamza's review.** On hamza's laptop the home page rendered half-styled (buttons misaligned, no drop zone box, Arial). Causes: (1) the dev server kept Tailwind CSS built from the old files, so classes new in the page were missing. `globals.css` now lists `@source` folders explicitly; after a pull, delete `app/.next` once and restart. (2) `next/font/google` needs the network in dev and fell back to Arial; Geist now comes from the `geist` npm package (offline). (3) The "2 Issues" badge: MediaPipe prints INFO/WARNING lines through `console.error`, which the dev overlay counts; those lines are now filtered (real errors still pass). The browser-extension hydration warning (Bitdefender attributes) is outside the app. New look: one dark "darkroom" theme with a safelight-orange accent (same on every OS setting), a logo mark, a two-column hero with a visible drop zone, one button system (primary / secondary / ghost, same height), a fanned-burst preview made from the sample photos, and a 3-step strip. Checked in dev and production builds at 1440 px and 390 px; e2e passes. Screenshots: `docs/figures/app/landing.png`, `landing_phone.png`.

---

## D25 · Accuracy push round 3: literature review → teacher probe, CLIP feature distillation, two-teacher student, small CLIP students (5 Dec 2026)

**Why a new direction.** Rounds 1–2 (D14–D16, D21, D23: logit distillation from Qwen and from the CLIP head, soft labels, shared augmentation, gentler fine-tuning, 288 px, EfficientNet-B2) all land within seed noise of the baseline (val hi-agree 0.70–0.75). Meanwhile a frozen CLIP ViT-B/16 + MLP head reaches 0.806 test hi-agree (D13). The gap is about **pretraining**, not the training recipe. hamza asked (5 Dec) for a broad literature search before more runs, and to beat the D22 bar of val hi-agree 0.75 clearly.

**Literature (what it says for us).**
- *Phototriage results:* Chang et al. 2016 (VGG-16 Siamese) 73.2%; SPS-MVG (Huang et al. 2022, multi-view graph) 74.7%; SPSNet (multi-view, 2023) 75.4%; light-head SqueezeNet (Microsoft 2018) 72.9% at 0.5 MB. Our EffB0 (0.730 test hi-agree) matches Chang; the frozen CLIP head (0.806) already beats every published number.
- *Fine-grained/series aesthetics:* FGAesQ (CVPR 2026, FGAesthetics) uses CLIP ViT-B/16; its biggest gain is DiffToken (pair-aware high-res tokens, +0.09), with a Bradley-Terry + ListMLE rank loss adding ~0.01.
- *CLIP features for aesthetics/IQA:* CSKD ("CLIP brings better features to visual aesthetics learners", 2023) aligns a MobileNetV2 to CLIP ViT-L/14 features on unlabelled images (cosine loss), then semi-supervised KD: AVA SRCC 0.661 → 0.706. "Revisiting vision-language foundations for NR-IQA" (2025): SigLIP2 > CLIP > DINOv3 > DINOv2 ≫ ResNet-152; encoder choice dominates.
- *Distilling CLIP into small students:* CLIP-KD (CVPR 2024): plain MSE feature mimicry is the best single method. TinyCLIP (ICCV 2023) and MobileCLIP/MobileCLIP2 (CVPR 2024, 2025) give ready CLIP-pretrained small encoders (TinyCLIP-ViT-8M: 8M; MobileCLIP2-S0: 11.4M).
- *Multi-teacher ("two models into one"):* AM-RADIO (CVPR 2024) and UNIC (ECCV 2024) distil CLIP + DINOv2 (+ others) into one student with one projector per teacher; UNIC's feature standardisation and teacher dropping are the parts that matter.
- *Comparative LMM IQA* (Compare2Score, NeurIPS 2024; Q-Align, Co-Instruct): strong but 7B-class; our Qwen teacher showed 96% position bias (D15).

**Shortlist, in order.**
1. **Teacher probe** (`python -m keepr.probe`): frozen features of 10 backbones (EffB0, MobileCLIP2-S0, TinyCLIP-8M, CLIP B/16, CLIP L/14, DFN L/14, SigLIP2 B/16 and SO400M, DINOv2 B/L) plus 6 two-teacher concatenations, linear and MLP BT heads, 3 seeds; flip TTA and series context (feature minus burst mean) as label-free variants; LAION aesthetic v2 zero-shot. Gives each teacher's val hi-agree ceiling and says whether two teachers beat one. About 1 GPU-hour.
2. **Feature distillation into EffB0**: the student copies the best teacher's embedding for every photo, then fine-tunes on pairs with the copy loss kept on. Rationale: our failed logit KD gave one number per pair on already-labelled pairs; an embedding carries hundreds of numbers per photo.
3. **Two-teacher student** (hamza's idea): same, with one projector per teacher (UNIC-style standardisation + teacher dropping). Only if the probe shows the concatenation beats the best single teacher.
4. **Small CLIP-pretrained students**: TinyCLIP-ViT-8M fine-tuned end to end. MobileCLIP2-S0 (11.4M) is over the <10M budget and is reported as a reference only, unless hamza relaxes the budget.
5. Cheap add-ons on the winner: flip TTA, series context, if the probe shows gains.

**Not chosen.** More logit KD / λ tuning (null twice, D14, D21). 7B VLM teachers (slow on T4, position bias). DiffToken/FGAesQ (needs an 86M ViT with pair input; our app needs a per-photo scorer). Graph/multi-view models (SPS-MVG, SPSNet: heavy, +1–2 pts over VGG). Bigger ImageNet CNNs (B2 no better, D23).

**Rules kept.** Student < 10M params, ONNX-exportable, trainable on a Kaggle T4. best.pt still selected by val all-pairs (D22 note); val hi-agree and test hi-agree reported for every run; any winner confirmed on 3 seeds.

**Results, step 1: teacher probe (5 Dec).** Kaggle `keepr-probe` v2 (commit 751b7f8, T4 ×2, 27 min) cached features of 12,522 photos (as shown + mirrored) for 6 backbones; TinyCLIP crashed (transformers now returns a ModelOutput from `get_image_features`, fixed in 03e98d0) and EffB0/DFN-L/DINOv2-B were dropped to save GPU quota. Heads (linear/MLP × base/TTA/series-context × 3 seeds) ran on hamza's laptop CPU, because a CPU Kaggle kernel blocked the GPU queue (his account starts one session at a time). Mean of 3 seeds; val = 1,135 pairs (642 hi-agree), test = 483 pairs (290 hi-agree).

| Features (frozen) | best head (by val hi) | val all | **val hi** | test all | test hi |
|---|---|---|---|---|---|
| CLIP-L/14 + SigLIP2-SO400M (concat) | MLP | 0.739 | **0.833 ± 0.013** | 0.729 | 0.827 ± 0.012 |
| SigLIP2-SO400M (428M) | MLP, TTA | 0.737 | 0.828 ± 0.013 | 0.723 | 0.821 ± 0.020 |
| SigLIP2-SO400M + DINOv2-L | linear, TTA | 0.724 | 0.820 | 0.678 | 0.764 |
| CLIP-L/14 + DINOv2-L | MLP, TTA | 0.720 | 0.819 | 0.680 | 0.777 |
| SigLIP2-B/16 (93M) | linear, TTA | 0.714 | 0.803 | 0.720 | 0.795 |
| CLIP-L/14 (304M) | MLP, TTA | 0.706 | 0.790 | 0.697 | 0.792 |
| **MobileCLIP2-S0 (11.4M)** | linear | 0.680 | **0.763 ± 0.007** | 0.692 | 0.796 |
| CLIP-B/16 (86M, the D13 reference) | MLP, TTA | 0.677 | 0.760 | 0.709 | 0.789 |
| DINOv2-L/14 (304M) | linear, TTA | 0.680 | 0.740 | 0.621 | 0.699 |
| LAION aesthetic v2 (CLIP-L + MLP), zero-shot | — | 0.593 | 0.654 | 0.654 | 0.754 |
| *Fine-tuned EffB0 baseline (D9/D22)* | — | 0.663 | 0.721 | 0.647 | 0.730 |

Reading:
- **SigLIP2 is the best teacher**, as the NR-IQA literature predicts; CLIP-L adds a little on top (two-teacher concat 0.833 vs 0.828, within noise but consistent on test). **DINOv2 hurts**: self-supervised features miss what people like in a photo, and adding them lowers test hi-agree by ~0.05.
- Frozen-feature heads already clear D22's bar (val hi ≥ 0.75) for every CLIP/SigLIP model, and for the first time val on *all* pairs passes 0.70 (0.74).
- **MobileCLIP2-S0, frozen, 11.4M params: val hi 0.763, test hi 0.796** — above every fine-tuned EfficientNet run (best 0.725) with no training. It is 14% over the <10M budget; decision asked of hamza (5 Dec).
- Flip TTA: +0.00 to +0.01. Series context (feature − burst mean): no gain, usually worse; dropped.
- The LAION aesthetic predictor is poor at within-burst ranking (val hi 0.65): generic aesthetics ≠ picking the best near-duplicate, as FGAesQ also reports.
- Failures: TinyCLIP extraction crash; a CPU heads kernel queued our GPU run for ~1.5 h; a power cut took the laptop offline mid-run (the heads run itself finished all 180 runs; files in `results/probe/`). CLIP-B/16 + DINOv2-L: val hi 0.789, test hi 0.779 (MLP, TTA), above CLIP-B/16 alone on val but not on test.

**Consequence for step 2.** The queued round (CLIP-L and CLIP-B teachers) was replaced by: EffB0 distilled from CLIP-L + SigLIP2 (two teachers) and from SigLIP2 alone; MobileCLIP2-S0 and TinyCLIP-8M fine-tuned end to end; flip TTA on (`eval.tta`). MobileCLIP2 needs `data.norm=unit` (its open_clip config uses mean 0, std 1).


**Results, step 2: round 3a v4 (5 Dec, seed 1).** Kaggle `keepr-r3a` v4 (commit 0438d66, T4 ×2, 2.9 h). Stage 1 = 15 epochs of feature distillation on the 10,838 train photos (no labels), stage 2 = the D5 pair recipe (4 epochs, lr 1e-4) + λ = 1 feature KD; flip TTA at evaluation; best.pt by val all-pairs.

| Run (seed 1) | params | val all | **val hi** | test all | **test hi** | ECE raw → T | best epoch |
|---|---|---|---|---|---|---|---|
| **EffB0 + feature KD from CLIP-L/14 + SigLIP2-SO400M** | 5.3M | **0.688** | **0.766** | 0.660 | **0.766** | 0.074 → 0.077 | 0 |
| EffB0 + feature KD from SigLIP2-SO400M only | 5.3M | 0.676 | 0.752 | 0.656 | 0.748 | 0.064 → 0.067 | 0 |
| MobileCLIP2-S0 fine-tuned end to end (lr 5e-5) | 11.4M | 0.664 | 0.737 | 0.689 | 0.779 | 0.101 → 0.077 | 2 |
| TinyCLIP-ViT-8M fine-tuned end to end (lr 5e-5) | 8M | 0.605 | 0.671 | 0.609 | 0.693 | 0.057 → 0.036 | 1 |
| *EffB0 baseline, 3 seeds (D9/D22)* | 5.3M | 0.663 | 0.721 | 0.647 | 0.730 | 0.117 → 0.061 | — |
| *MobileCLIP2-S0 frozen + linear head, 3 seeds (step 1)* | 11.4M | 0.680 | 0.763 | 0.692 | 0.796 | — | — |

Reading:
- **Feature distillation is the first change that moves the EfficientNet student**: +0.045 val hi, +0.036 test hi and +0.025 val all over the baseline mean, and the first EffB0 run above the D22 bar (0.75) by more than seed noise. Single seed; 3-seed confirmation is `keepr-r3b` (seeds 0, 2).
- **Two teachers > one** (hamza's idea): +0.014 val hi and +0.018 test hi over SigLIP2 alone (one seed each).
- Every pair stage peaks at epoch 0–2 and then overfits (val loss rises from epoch 1); the gain comes from the KD pre-stage. Stage-1 KD loss was still falling at epoch 15 (two-teacher 1.94 → 0.76).
- **End-to-end fine-tuning hurts the CLIP-pretrained students on val**: MobileCLIP2-S0 drops from 0.763 frozen to 0.737 fine-tuned (test rises to 0.779; noisy), and TinyCLIP is weak (0.671), in line with its 41% ImageNet zero-shot. TinyCLIP distillation was not run (hamza, 5 Dec: wrap up).
- Decision (5 Dec): the student stays under 10M (EffB0 + two-teacher feature KD); the MobileCLIP2-S0 budget question was withdrawn because the <10M student already matches it on val. MobileCLIP2-S0 frozen stays as a reference row.
- Cost: the SigLIP2-SO400M teacher made each KD run ~2.4 h (my estimate was 1–1.5 h); about 3× CLIP-L per photo.

**Results, step 3: 3-seed confirmation (5 Dec).** Kaggle `keepr-r3b` (commit 338b087, T4 ×2, 2.3 h, seeds 0 and 2 in parallel, no errors), with the same recipe as seed 1. Files are in `results/r3b/`; seed 1 is in `results/r3a/`.

| EffB0 + CLIP-L & SigLIP2 feature KD | val all | **val hi** | test all | **test hi** | test ECE raw → T (T) | acc@80% coverage | best epoch |
|---|---|---|---|---|---|---|---|
| seed 0 | 0.700 | 0.779 | 0.644 | 0.745 | 0.067 → 0.074 (0.78) | 0.698 | 0 |
| seed 1 | 0.688 | 0.766 | 0.660 | 0.766 | 0.074 → 0.077 (0.81) | 0.664 | 0 |
| seed 2 | 0.695 | 0.776 | 0.667 | 0.769 | 0.073 → 0.047 (1.35) | 0.698 | 1 |
| **mean ± sd** | **0.694 ± 0.006** | **0.774 ± 0.007** | 0.657 ± 0.012 | **0.760 ± 0.013** | 0.071 → 0.066 | 0.687 | — |
| *EffB0 baseline, 3 seeds, all 4 epochs (D27)* | 0.656 | 0.712 | 0.640 | 0.714 ± 0.019 | 0.108 → 0.055 | 0.667 | — |

Reading:
- **D22 target met on every seed**: val hi ≥ 0.75 with the lowest seed at 0.766, 0.016 above the bar and 2.4 sd above it. Over the all-4-epoch baseline (D27): **+0.062 val hi, +0.046 test hi, +0.039 val all**, with the same 5.3M student and the same browser cost. (Against the old baseline, whose seed 0 trained for 10 epochs: +0.053, +0.030, +0.031.) The student uses flip TTA and the baseline does not; TTA is worth +0.00 to +0.01 in the probe.
- Test hi 0.760 is above the published Phototriage numbers (Chang 2016 73.2%, SPS-MVG 74.7%, SPSNet 75.4%). Those are all-pairs accuracies on their protocol, so this is context and not a like-for-like claim.
- The student keeps ~93% of its frozen two-teacher upper bound (0.774 / 0.833 val hi) with ~150× fewer parameters (5.3M vs ~730M for CLIP-L + SigLIP2-SO400M).
- **Miss: calibration.** The KD student starts better calibrated than the baseline (raw ECE 0.071 vs 0.117), but temperature scaling is unreliable on it. T < 1 on seeds 0 and 1 (the model is under-confident) made test ECE slightly worse; only seed 2 improved. Fitting T on val all-pairs does not transfer well here; recheck the ECE claim per seed for the paper.
- Abstention: dropping the 20% least confident pairs lifts test all-pairs by +0.030 on average (0.657 → 0.687), still short of H3's +5 points.
- Pair stages still peak at epoch 0–1, so stage 1 carries the gain (see the round 3a reading).

**Final model locked (5 Dec, hamza: "wrap our tests after these ones run").** The student is **EffB0 + CLIP-L & SigLIP2 feature KD, seed 0** (`20261205_effb0fkd_l14sig_s0`, best.pt on the laptop in `kout_r3b/`; not in git). We picked seed 0 by val all-pairs accuracy (0.700, the highest), our standing best.pt rule (D22). It also has the highest val hi. Test scores were not used to pick it, even though seed 0 has the lowest test hi (0.745). The paper reports the 3-seed mean. Next: `python -m keepr.export --ckpt kout_r3b/.../best.pt` to INT8 ONNX and swap it into the app (D26). Experiments for accuracy are closed.

**Ensemble check (6 Dec, 3 AM PKT, hamza's ask; no GPU).** Mean of saved logits from the D25 students, computed in the cloud from the preds in git. Files are in `results/ensemble/summary.csv`. High-agreement here uses the strict rule (vote_frac > 0.7 or < 0.3), which gives 289 test pairs, so single-model test numbers differ from the official 290-pair ones by up to 0.003.
- 3 two-teacher seeds averaged: **val hi 0.782, test hi 0.772**. The single-model means are 0.774 and 0.762, so averaging gives about +1 point at 3× the size and compute (15.9M params, 3 forward passes per photo).
- All 4 EffB0 students (+ SigLIP-only): val hi 0.784, test hi 0.782 (+1.0 / +2.0) at 4× the cost (21.2M).
- 2 seeds (0 + 2, 10.6M): val hi 0.782, test hi 0.775.
- **Verdict:** a real but small gain. It is below hamza's bar for doubling the parameters (+2 points val hi), and it breaks the <10M budget. It goes in the paper as an ensemble row, and the app keeps the single seed 0 model.

**MobileCLIP2-S0 + two-teacher feature KD (6 Dec, hamza's ask; Kaggle `keepr-mc2kd` at d4c4c70, seed 1, 2.5 h after a 3 h queue).** Same recipe as the EffB0 student (stage 1 KD lr 1e-4, then the pair stage at lr 5e-5, `data.norm=unit`, flip TTA). Files are in `results/r3c/`.

| Run | params | val all | **val hi** | test all | **test hi** | ECE raw → T (T) | acc@80 (test) | best epoch |
|---|---|---|---|---|---|---|---|---|
| **MobileCLIP2-S0 + KD, seed 1** | 11.4M | 0.698 | **0.791** | 0.694 | **0.783** | 0.080 → 0.068 (1.17) | 0.716 | 0 |
| EffB0 + KD, seed 1 (same seed) | 5.3M | 0.688 | 0.766 | 0.660 | 0.766 | 0.074 → 0.077 | 0.664 | 0 |
| EffB0 + KD, 3-seed mean (locked) | 5.3M | 0.694 | 0.774 | 0.657 | 0.760 | 0.071 → 0.066 | 0.687 | — |
| MobileCLIP2-S0 frozen + linear (probe) | 11.4M | 0.680 | 0.763 | 0.692 | 0.796 | — | — | — |
| MobileCLIP2-S0 fine-tuned, no KD (r3a) | 11.4M | 0.664 | 0.737 | 0.689 | 0.779 | 0.101 → 0.077 | 0.718 | 2 |

- Against hamza's switch bar (val hi ≥ 0.794, i.e. +2 points over EffB0 for about 2× the parameters): **0.791 is just below the bar, so EffB0 stays.** The gain is +1.7 val hi and +2.3 test hi over the EffB0 mean (+2.5 / +1.7 against EffB0 on the same seed). It's one seed; the EffB0 seed spread is ±0.007.
- KD helps MobileCLIP2 as well: +5.4 val hi over plain fine-tuning (0.737) and +2.8 over the frozen probe. This supports the paper's claim that feature KD from CLIP-L + SigLIP2 transfers across student architectures.
- Abstention works better on this student: acc@80 is 0.716 against 0.694 at full coverage (+2.2 points), versus +3.0 for the EffB0 mean.
- Overfits after epoch 0 like every other pair stage (val loss 0.585 → 0.762 by epoch 3).
- Paper: reported as the accuracy-vs-size row (Pareto point above the <10M student). Confirming it would take 2 more seeds (~5 GPU h). **hamza (6 Dec): keep EffB0, no more MobileCLIP2 seeds; the accuracy round is closed.**

**Export (5 Dec, laptop CPU, main at cf10f32).** `python -m keepr.export` on seed 0 best.pt wrote `app/public/models/` (git-ignored). FP32 is 16.0 MB with max |Δ| 3e-6 vs PyTorch. **INT8 weights-only is 4.3 MB with max |Δ| 0.014 logits; this is the file to ship.** INT8 dynamic is broken (scores off by ~3); don't use it. T = 0.781, ImageNet mean/std, 224 px. The app scores one view per photo (no flip TTA), so expect up to ~0.01 below the TTA numbers above. App unit tests pass 7/7 with the new files. Test-pair accuracy of the ONNX files was not re-measured, because the images are not on the laptop.

---

## D24 · Event grouping for large folders: EXIF trust check + event → scene → person → burst hierarchy (PROPOSED, 5 Dec 2026)

**Status.** Design only, not built. hamza (5 Dec): wait until the final model is locked, then build it as the end-of-project add-on. Full design: [`docs/planning/event_grouping_design.md`](planning/event_grouping_design.md).

**Finding.** Today's `/bursts` grouping (D18/D19) is one level of average-linkage clustering on `0.75·cos(embed) + 0.25·cos(colour layout)`. It reads no EXIF time, GPS or faces, and is O(n³). On a conference folder it would merge a whole prize ceremony or talk session into one group (one "Best" for all recipients/speakers), because the background dominates and the scorer embed was trained for quality, not identity.

**Proposed.** (1) Read `DateTimeOriginal`/sub-seconds/camera/GPS with exifr; never use file modified time. A per-folder, per-camera rule-based trust check (coverage, not collapsed to one time, plausible dates, time-neighbours look more alike than random pairs); on failure fall back to visual only and tell the user. (2) Hierarchy: events from adaptive time gaps (+ GPS jumps > 1 km), scenes from time-constrained agglomerative clustering (also fixes the O(n³) cost), a person split, then bursts. (3) Person split: BlazeFace + a small face-embedding net; identities seen in ≥ 50% of a scene are "constant" (presenters, chair), a change in the main "varying" face starts a new sub-group. No retraining.

**Alternatives.** Always trust EXIF (fails on transfers); ignore time (loses the strongest event signal); a learned clock-error classifier (no labels); flat HDBSCAN (no time or people); person re-ID or CLIP crops for the split (heavier / encode clothes not identity); VLM captions (too slow in browser).

**Evaluation.** Phototriage series for bursts (D19); 2–3 hand-labelled real event folders (event/scene/subject/burst ids) as a test set; stress tests (all timestamps set to one value, EXIF stripped, one camera +1 h, shuffled times); ARI/NMI per level, event boundary F1, subject coverage (share of recipients that get their own Best), trust-check detection/false-alarm rates, seconds per 1,000 photos; ablation visual → +time → +GPS → +faces.

---

## D23 · Round 2 of the accuracy push: soft + shared on 3 seeds, a middle fine-tuning setting, EfficientNet-B2 (5 Dec 2026)

**What.** Follow-ups to D16, run on Kaggle T4 ×2 (`keepr-softshared-a`, `keepr-softshared-b` at commit 3a20195; `keepr-effb2`). Files in `results/ablations/<run>/`, rows in `results/results_sheet.csv`. Val high-agreement (D22's new checkpoint metric, 642 pairs) is shown next to val on all pairs.

| Run | val all | **val hi-agree** | test hi-agree | test all | ECE raw |
|---|---|---|---|---|---|
| Baseline seed 1 (reference) | 0.657 | 0.720 | 0.710 | 0.642 | 0.140 |
| Baseline, 3 seeds (D9) | 0.663 ± 0.009 | 0.721 ± 0.013 | 0.730 ± 0.018 | 0.647 | 0.117 |
| Soft labels only, seed 0, 4 ep | 0.664 | 0.713 | 0.714 | 0.654 | 0.037 |
| Soft labels only, seed 1, 4 ep (D16) | 0.662 | **0.746** | 0.721 | 0.646 | 0.049 |
| Soft labels only, seed 2, 4 ep | 0.668 | 0.717 | 0.717 | 0.634 | 0.060 |
| **Soft labels only, 3 seeds** | 0.665 ± 0.003 | **0.725 ± 0.018** | 0.717 ± 0.003 | 0.645 ± 0.010 | 0.049 |
| Soft + shared, 6 ep, seed 0 | 0.648 | 0.706 | 0.703 | 0.646 | 0.055 |
| Soft + shared, 6 ep, seed 1 | 0.646 | 0.710 | 0.721 | 0.658 | 0.044 |
| Soft + shared, 6 ep, seed 2 | 0.669 | 0.718 | 0.734 | 0.640 | 0.053 |
| **Soft + shared, 3 seeds** | 0.654 ± 0.013 | 0.711 ± 0.006 | 0.720 ± 0.016 | 0.648 ± 0.009 | 0.051 |
| Middle fine-tuning (backbone lr 3e-5, none frozen), seed 1 | 0.639 | 0.692 | 0.669 | 0.607 | 0.063 |
| EfficientNet-B2 (7.7M), seed 1, 4 ep | 0.656 | 0.710 | 0.707 | 0.615 | 0.086 |
| EfficientNet-B2 + soft labels, seed 1, 4 ep | 0.644 | 0.701 | 0.659 | 0.592 | 0.061 |

**Reading.**
- **Combining soft labels and shared augmentation does not add up.** Over 3 seeds it is no better than the baseline on any accuracy metric (val all 0.654 vs 0.663; test hi-agree 0.720 vs 0.730) and worse than soft labels alone on seed 1 (val hi-agree 0.710 vs 0.746). The 2 extra epochs do not help: val accuracy is flat from epoch 1 to 5 in all three seeds, so soft labels' "still improving at epoch 3" in D16 did not continue.
- What the combination does keep is calibration: raw ECE 0.051 ± 0.005 without temperature scaling, against 0.117 for the baseline.
- **Middle fine-tuning still underfits** (val 0.639, train loss 0.534 after 4 epochs). Lowering the backbone lr hurts at any setting tried; the default single lr of 1e-4 stays.
- **Soft labels alone, 3 seeds: val hi-agree 0.725 ± 0.018**, the same as the baseline (0.721 ± 0.013). Seed 1's 0.746 was the lucky seed. **No run reaches the D22 bar of 0.75 on a 3-seed mean.** Soft labels' lasting gain is calibration (raw ECE 0.049 vs 0.117), not accuracy.
- **EfficientNet-B2 (7.7M params) is not better than B0** on seed 1: val hi-agree 0.710 vs 0.720, test hi-agree 0.707 vs 0.710, test all pairs 0.615 vs 0.642. It overfits faster (train loss 0.17 at epoch 3, best epoch 0) and costs about 1.4× the training time. With soft labels it is worse again (0.701). A bigger ImageNet CNN is not the lever; the frozen CLIP head (0.806 test hi-agree) suggests pretraining matters more than size.

**Overall.** Across 20+ runs on 5 Dec (distillation with two teachers, four single-change ablations, a combination, two fine-tuning schedules, a bigger backbone), every EfficientNet student sits at val ≈ 0.65–0.67 all pairs and 0.70–0.75 high-agreement, i.e. within seed noise of the baseline. The accuracy ceiling for this student on Phototriage appears to be reached with ImageNet-pretrained CNNs; what the work did change reliably is calibration. EfficientNet-B2 was stuck in Kaggle's queue for about 2 h until hamza cancelled the stale sessions.

---

## D22 · 12 Dec go/no-go target changed: val ≥ 0.70 (all pairs) → val high-agreement ≥ 0.75 (5 Dec 2026)

**Decision (hamza, 5 Dec).** The 12 Dec checkpoint now asks: does the student reach **pair accuracy ≥ 0.75 on validation high-agreement pairs** (vote_frac > 0.7 or < 0.3, the same rule as the test set, D6; 642 of the 1,135 val pairs)? Old target: **val pair accuracy ≥ 0.70 on all 1,135 val pairs** (roadmap 12 Dec milestone, next_steps.md).

**Why it changed.**
- Nothing we trained gets near 0.70 on all val pairs, including the CLIP ViT-B/16 head (86M params): 0.670 (D13). Baseline 0.663 ± 0.009; all distillation and ablation runs 0.65–0.67 (D14, D16, D21).
- About 43% of val pairs have near-split votes (between 0.3 and 0.7). Raters themselves disagree on these, so a model that ranks the clear pairs well can still score low on all pairs. The "all pairs" ceiling is set by rater noise, not by the model.
- High-agreement accuracy is the metric our test numbers, H1 and Chang 2016 use. Judging val the same way keeps the checkpoint consistent with what we report.
- 0.75 is a real but reachable bar: baseline val hi-agree is 0.70–0.74 per seed, and soft labels give 0.746 on seed 1 (D16).

**What it could affect (check here first if something looks off later).**
- **Model selection.** `best.pt` is still chosen by val accuracy on **all** pairs (`train.py`). The checkpoint metric is now different from the selection metric. If a run passes on one and fails on the other, this is why. Not changed in code yet.
- **Sample size.** The checkpoint now rests on 642 pairs instead of 1,135, so its standard error is about ±0.017 instead of ±0.014. Differences under about 0.03 between runs are noise.
- **Scorecard and memo.** The feasibility gate "val ≥ 0.68 (all pairs)" for 4 Dec is **unchanged**: it was a separate, already-reported check. Only the 12 Dec target changed. Updated: README, `docs/memo_feasibility.md`, `docs/planning/next_steps.md`, `docs/planning/execution_plan_5dec.md`, `docs/planning/roadmap.md` (12 Dec milestone).
- **H1 is not affected.** H1 is about test high-agreement accuracy relative to CLIP, not about this checkpoint.
- **Comparability.** Older notes that say "val 0.66 < 0.70" refer to the old target. Val all-pairs is still reported for every run (results_sheet `val_pair_acc`), so nothing is lost.
- **Risk of goalpost-moving.** The paper must state the original target, the change, and this reason. Report both metrics.

**How to revert.** Set the 12 Dec target back to "val ≥ 0.70 on all pairs" in the five files above (search for D22), and treat every run's `val_pair_acc` column as the gate. No code or result changes are needed, because val all-pairs is still computed for every run.

**Alternatives considered.** Keep 0.70 on all pairs (likely NO-GO for reasons outside the model's control). Gate on student ≥ 0.95 × CLIP on val (already passes at 0.99, so it would be a formality).

## D21 · CLIP-head teacher (step 9): a cleaner teacher than Qwen, but distillation still gives no accuracy gain (5 Dec 2026)

**What.** `python -m keepr.clip_teacher` turns the frozen CLIP ViT-B/16 + MLP head (D13, 0.806 test hi-agree) into a teacher for the EffB0 student. The train series are split into 5 folds; each fold's train pairs are scored by heads trained on the other 4 folds (3 seeds, logits averaged, best epoch on val), so the teacher never labels a pair it was fitted on. A feature head has no presentation order, so `p_ab = p_ba`; the temperature (1.58) is fit on the out-of-fold logits against vote_frac and baked into the CSV, and distillation runs with `temperature=1.0`. Everything else matches the Qwen runs (D15): `weighting=none`, λ = 0.5, 4 epochs. Teacher built on Kaggle CPU in 152 s inside the GPU kernel `keepr-kd-clip-s01` (commit c87accb), seeds 0 and 1 trained in parallel on T4 ×2. Files: `results/distill/clip_teacher/` (teacher CSV + report) and `results/distill/<run>/` (config, log, preds, metrics, plots; also the Qwen seeds 1-2 from `keepr-distill-s12`).

**Teacher quality, out-of-fold on all 10,940 train pairs.**

| Teacher | acc all | acc high-agreement | corr with vote_frac | mean entropy weight | position bias |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B, orders averaged (D14) | 0.669 | 0.750 | 0.49 | 0.055 | picks 2nd photo 96% |
| CLIP head, cross-fitted | **0.693** | **0.774** | **0.54** | 0.069 | none (order-free) |

**Student results (test = 290 high-agreement pairs; val = all 1,135 val pairs).**

| Run | val acc | test hi-agree | ECE raw → scaled |
|---|---|---|---|
| Baseline, 3 seeds (D9) | 0.663 ± 0.009 | 0.730 ± 0.018 | 0.117 → 0.061 |
| Qwen teacher, 3 seeds (D14) | 0.660 ± 0.008 | 0.714 ± 0.031 | 0.057 → 0.046 |
| CLIP teacher, seed 0 | 0.664 | 0.728 | 0.056 → 0.058 |
| CLIP teacher, seed 1 | 0.663 | 0.724 | 0.074 → 0.085 |
| CLIP teacher, 2 seeds | 0.664 ± 0.001 | 0.726 ± 0.002 | 0.065 → 0.072 |

**Reading.**
- The CLIP teacher is better than Qwen on every teacher metric and has no order bias, so the "biased teacher" explanation for Qwen's null result is now tested: a cleaner teacher does **not** move the student either. Val stays at 0.663–0.664, test hi-agree 0.726 is inside the baseline's 0.730 ± 0.018. **No accuracy gain; the 0.70 val target is not reached.**
- Like Qwen, the teacher term lowers raw ECE (0.117 → 0.065) and the fitted temperature drops to about 1, so distillation mainly regularises confidence.
- Likely reason: the teacher is only ~0.02–0.04 better than the student on high-agreement pairs, and every train pair already has a human label, so the soft target adds little new information at λ = 0.5. A teacher term could matter more on unlabelled photos (e.g. extra Phototriage series or the phone set), which we don't have labels for anyway.
- Seed 2 not run: two seeds already sit at ±0.002, and the GPU slots were needed for the ablations (D16).

**Failures and notes.** My first push duplicated the Qwen seeds 1-2 kernel another session had launched a minute earlier; I deleted mine before it ran. Kaggle allows only 2 GPU batch sessions at once, so ablate A/B queued behind these runs.

**Next.** Distillation (either teacher) is not the route to val ≥ 0.70 at this λ. Options if it is revisited: tune λ on val (1.0, 2.0), or distil on extra unlabelled photos. The ablations in D16 (shared augmentation, gentler fine-tuning, soft labels, 288 px) are the remaining accuracy levers.

---

## D20 · Face pseudo-labels, first pass (row 35): MediaPipe on 12.5k Phototriage photos, thresholds fit on CEW and CelebA (5 Dec 2026)

**What.** `python -m keepr.face_labels` runs MediaPipe FaceLandmarker (Tasks API; 478 landmarks, blendshapes, head-pose matrix) on every Phototriage photo in `pairs.csv` (resized to ≤ 1280 px for detection, measurements in full-resolution pixels), on all CEW faces and on a 6,000-face CelebA sample. Per face: EAR (6-point eye landmarks, both eyes averaged), yaw and pitch, Laplacian variance of the face crop resized to 112×112 before measuring, and the MediaPipe blink and smile blendshapes as extra columns. Kaggle CPU run `keepr-faces` (652 s). Output: `results/face_labels/face_labels.csv` (9,542 rows, the `data/face_labels.csv` contract plus `blink`, `smile_score`, `split`) and its `.report.txt`; copy it to `data/face_labels.csv` to use it (data/ is not committed).

**Thresholds (none set on the check set; each fit on one random half and scored on the other).**

| Pseudo-label | Rule | Fit on | Balanced acc, held-out half |
|---|---|---|---|
| eyes_open | EAR ≥ 0.204 | CEW closed (1,186) vs CelebA non-narrow-eye faces (5,283) | 0.983 |
| eyes_open (alt) | 1 − blink ≥ 0.713 | same | 0.978 |
| smile | smile blendshape ≥ 0.338 | CelebA `Smiling` (5,964) | 0.893 |
| sharp | blur_var ≥ 116.8 | CelebA not `Blurry` | 0.801 |
| gaze_camera | \|yaw\| and \|pitch\| ≤ 20° | fixed heuristic, no gaze labels exist | not measured |
| eyeglasses | CelebA `Eyeglasses` label | CelebA rows only | label, not predicted |

**Phototriage.** 12,522 photos, 1,730 (13.8%) with at least one face, 2,392 faces (train 2,079, val 216, test 97). Pseudo-label rates: eyes open 0.80, smile 0.62, looking at camera 0.65, sharp 0.83.

**Failures and caveats.**
- The Kaggle CEW copy (`ketkibkulkarni/cew-eyes-dataset`) has the 1,192 **closed**-eye faces only, no open ones. Open-eye examples come from CelebA faces without `Narrow_Eyes` instead. The EAR score is geometric, but the two classes come from different datasets, so 0.983 may partly measure dataset differences. The real check is the hand-labelled face check set (B).
- EAR works less well with glasses: on CelebA, 94.2% of faces without glasses pass the eyes-open rule against 88.0% with glasses (most CelebA faces have open eyes, so the gap is mostly errors).
- `sharp` is the weakest rule (0.801), and CelebA `Blurry` is only 4.6% positive, at 178×218 px, unlike Phototriage's large crops.
- Only 13.8% of Phototriage photos get a face. The detector is MediaPipe's short-range model at ≤ 1280 px, so small faces in group and landscape shots are likely missed; detection recall is not measured yet.
- The first smoke run used the wrong CEW assumption (both classes) and fit a meaningless EAR threshold of 0; caught before the full run.

**Next.** B's ~200-crop check set (`data/face_check.csv`, joins on `face_id`) gives the real accuracy of each pseudo-label. A full-range detector or tiling would raise face recall if the check set shows many misses.

---

## D19 · /bursts grouping checked on real Phototriage series: embed weight 0.75, threshold 0.45 beats the D18 default (5 Dec 2026)

**What.** `scripts/check_bursts.py` runs the app's grouping (blend of embed cosine and 8×8 colour-layout cosine, average linkage, stop below the threshold; `app/lib/bursts.ts`) on Phototriage **val** series, which are real near-duplicate sets, so a series is a ground-truth group. A simulated camera roll pools 8 series; 200 rolls of 8 random series and 200 rolls of 8 consecutive series ids (neighbours are often the same trip, the harder case). Score: adjusted Rand index (ARI) against series membership. Model: the INT8 weights-only scorer re-exported with `embed` (D18). Kaggle CPU run `keepr-bursts-check`; outputs in `results/bursts_check/` (grid.csv, similarity.csv, bursts.log).

**Result.** 1,181 val photos in 456 series (median 2 per series).

| Setting | ARI, random rolls | ARI, consecutive rolls | groups found (8 true) |
|---|---|---|---|
| D18 default: weight 0.5, threshold 0.50 | 0.790 | 0.742 | 10.1 |
| weight 0.75, threshold 0.40 | **0.867** | 0.789 | 8.8 |
| weight 0.75, threshold 0.45 | 0.856 | **0.809** | 9.2 |
| embed only (1.0), threshold 0.45 | 0.831 | 0.779 | |
| colour layout only (0.0), best threshold | 0.481 | 0.474 | |

- On real series the embedding carries most of the grouping signal; the colour layout alone is weak (ARI ≤ 0.48). Mixing in 25% layout still helps a little over embed only (0.856 vs 0.831 at 0.45).
- This is the opposite lean from the synthetic demo set in D18, where embed alone split blurred copies from sharp ones. Phototriage series hold real variation (pose, framing, timing), not synthetic blur, so the real-data check should win; the synthetic failure mode stays a known limit.
- Same-series vs different-series similarity at weight 0.75: mean 0.626 vs 0.112; 10th percentile of same-series 0.370 vs 90th percentile of different-series 0.270, so a threshold around 0.40–0.45 sits in the gap.

**Recommendation (not applied).** Set `MODEL_WEIGHT = 0.75` and `THRESHOLD.initial = 0.45` in `app/lib/bursts.ts`. Not changed here because the app is owned by the D18 thread. Caveat: weight and threshold were picked on val, so these ARIs are optimistic by a little; there is no separate burst test set yet.

---

## D18 · App: burst grouping + "Best" badge (row 33), screenshots + speed (row 38) (5 Dec 2026)

**What.** New `/bursts` page: drop in a camera roll, it scores every photo once with the shipped INT8 weights-only model (D12), groups the photos into bursts, and in each burst marks **Best**, or **Not sure** on the top two when the calibrated P(best beats runner-up) = sigmoid((s1 − s2)/T), T = 1.49, is below 0.60. A slider sets how strict grouping is ("Same event" 0.30 ↔ "Exact burst" 0.80, default 0.50). Screenshots in `docs/figures/app/` (home, bursts, bursts at strict 0.80, speed).

**How grouping works.** `python -m keepr.export` now gives the ONNX model a second output, `embed` (the 1280-d pooled features the head reads, L2-normalised), so grouping costs no extra forward pass and no second model. The score output is unchanged: the re-exported INT8 file gives bit-identical scores to the shipped one (max diff 0.0 on a test batch), so D12's accuracy numbers still hold. Similarity = 0.5 × cosine(embed) + 0.5 × cosine(8×8 colour layout, per-channel standardised). Groups come from average-linkage clustering, stopped at the slider threshold.

**Why the blend, not the embedding alone (a surprise worth logging).** The fine-tuned backbone has learned *quality*: a sharp shot and a blurred copy of the same scene can have cosine ≈ 0 (min same-scene similarity −0.04, while the max across different scenes is 0.39), so embedding-only grouping split bursts by quality. Earlier blocks were less extreme but mixed scenes (block-1 different-scene similarity up to 0.93). The colour layout is robust to blur and exposure but knows nothing about content; the blend keeps both. On the demo set (5 scenes, 22 photos): blend separates scenes at every threshold 0.3–0.6 (adjusted Rand 1.00), embedding-only reaches 0.91 at best. Alternatives: a second, generic embedding model (e.g. ImageNet MobileNet, +2–5 MB download and a second pass per photo), perceptual hashes (fail on small camera motion), capture-time EXIF gaps (often stripped, and say nothing about content). Average linkage instead of single linkage, so one in-between photo cannot chain two bursts together.

**Limits (honest).** The threshold and the 0.5 weight were checked on a *synthetic* demo set only (`scripts/make_demo_bursts.py`: scikit-image sample photos with motion blur, dark, defocus, bright+noisy variants, plus the real motorcycle stereo pair), not on real bursts. Next check: Phototriage series as ground-truth groups (val split, on Kaggle), pick weight and default threshold there. The 0.60 "Not sure" cut is provisional until the abstention threshold is chosen on val.

**Results.**
- Grouping: 22 demo photos → exactly the 5 true bursts at 0.30 and 0.50; 11 groups at 0.80 (strict mode splits off the degraded shots, as intended).
- Best badge: the clean shot or the bright+noisy shot wins every burst; motion-blurred, dark and defocused shots always rank lower. **Failure found:** the model ranks a heavily noisy, over-brightened copy above the clean original in 3 of 4 scenes (cat 1.89 vs 0.79; astronaut and coffee are close and correctly flagged Not sure). Phototriage has no synthetic sensor noise, and the model seems to like vivid, "detailed"-looking images. Worth a sentence in the report's limitations; a noise augmentation could fix it later.
- Speed (cloud, headless Chromium, wasm, 4 threads, 50 synthetic photos): 39–49 ms/photo with the new two-output model vs 47 ms for the old score-only file in the same session, so the `embed` output adds no measurable cost. The headline browser number stays **63.2 ms/photo** (hamza's laptop, D12); the cloud runs are a different machine. In-page, `/bursts` reported 75–88 ms/photo including the first, cold photos.

**For the project.** Row 33 done (feature works on the real model), row 38 done (3+ screenshots, speed number). To use it on a laptop: re-run `python -m keepr.export` so the model file has `embed`.

---

## D17 · Feasibility scorecard, 2 plots, phone-set protocol (5 Dec 2026)

**What.** Scorecard filled (checklist v2.5), 2 plots from the 3 baseline seeds (`scripts/scorecard_plots.py` → `results/figures/scorecard_*.png`, numbers in `scorecard_numbers.json`), memo 1.1 with a teacher section waiting on distillation seeds 1–2, and the shifted phone-set protocol with a Label Studio config and `scripts/phone_set.py` (clean + strip EXIF, make pair tasks, collect votes).

**Choices.** Plots use all 3 seeds (seed curves thin, mean bold) instead of seed 0 alone, since seed 0 is the 10-epoch outlier (D9). Temperature is fit per seed on its own val predictions, as in D7. The phone set is labelled as **pairs** with random left/right order and a "Can't decide" option, not as "pick the best of the series": pairs give a `vote_frac` comparable with Phototriage, random order cancels rater position bias (the failure we saw in the VLM teacher, D15), and toss-ups are kept for the abstention analysis. Alternative considered: Label Studio's `Pairwise` tag; rejected because it has no "can't decide" option.

**Results to log (failures and passes).**
- Pass: data, seed stability (val std 0.009), browser speed (63.2 ms), trust (ECE 0.117 ± 0.041 → 0.061 ± 0.016).
- Grey zone: student val accuracy 0.663, 0.017 below the 0.68 go line.
- Miss: abstain-on-20% gain is +2.4 ± 0.7 pts, below the checklist's 3 pts and far below H3's 5 pts. The trust row passes on ECE only.
- Miss: student ÷ CLIP = 0.91 on test high-agreement (H1 needs 0.95).
- Note: two sessions filled the scorecard at the same time on 5 Dec; the seed-0-only plot copies were replaced by the 3-seed plots, and the memo was edited in place (1.0 → 1.1) rather than duplicated.
## D16 · Accuracy push toward val ≥ 0.70: shared pair augmentation, gentler fine-tuning, soft labels, one change per run on seed 1 (5 Dec 2026)

**Decision.** Three new switches, all off by default so the D5 baseline is unchanged:
- `data.pair_aug=shared`: one random crop (as fractions of each image) and one flip per pair, applied to both photos. Independent crops mean part of the score gap the model has to explain is crop noise rather than photo quality.
- `train.backbone_lr` and `train.freeze_stages`: a lower lr for the backbone than for the head, and the stem plus the first N EfficientNet stages frozen. Every run so far peaks at epoch 1 and val loss then rises, which is overfitting; low-level filters from ImageNet don't need to move.
- `train.soft_labels=true` (already existed, D5): BCE target = vote fraction instead of the 0/1 majority, so a 3-2 vote no longer counts as much as a 5-0 one.

**Protocol.** Each change runs alone on **seed 1**, 4 epochs (2-3 for gentle fine-tuning), and is compared with the 4-epoch baseline seed 1 (val 0.657, test hi-agree 0.710). Seed 1 has two identical runs (`20261129_effb0_s1`, `20261204_effb0kd_none_s1`, within 0.001), so a difference is the change, not noise from the run. Winners are then combined and run on 3 seeds. Selection uses val only.

**Alternatives.** Run all changes at once (fast, but we wouldn't know what helped, which the paper and viva need). Use seed 0 (its baseline was a 10-epoch run, so no clean comparison). Blur or colour augmentation (rejected: they change the very quality cues the model judges). A bigger backbone (kept for last: it costs browser speed and the H1 parameter budget).

**Checks.** CPU smoke test on synthetic pairs: training runs with all switches on; with defaults it prints `backbone_lr=lr, freeze_stages=0`, the same optimisation as D5. The shared crop gives the same crop and flip to both images even when their sizes differ.

**Results (5 Dec, seed 1, Kaggle `keepr-ablate-a` and `keepr-ablate-b` at commit 94a14b9, two runs per kernel in parallel on T4 ×2).** Files in `results/ablations/<run>/`, rows in `results/results_sheet.csv`.

| Run (one change each) | val acc | test hi-agree | test all | ECE raw → scaled | best epoch |
|---|---|---|---|---|---|
| Baseline seed 1 (reference) | 0.657 | 0.710 | 0.642 | 0.140 → 0.079 | 1 |
| Shared pair augmentation | 0.657 | **0.738** | **0.675** | 0.144 → 0.055 | 3 |
| Gentle fine-tuning (backbone lr 1e-5, freeze 2 stages, 3 ep) | **0.556** | 0.600 | 0.576 | 0.037 → 0.030 | 1 |
| Soft labels (vote_frac) | 0.662 | 0.721 | 0.646 | 0.049 → 0.055 | 3 |
| Input 288 px | 0.662 | 0.721 | 0.661 | 0.116 → 0.059 | 2 |

**Reading (selection on val only).**
- **None reaches val 0.70.** The best val is 0.662 (soft labels, 288 px), +0.005 over the reference, which is inside seed noise (baseline seeds span 0.657–0.673).
- Shared augmentation leaves val unchanged but gives the best test numbers (0.738 hi-agree, 0.675 all, +0.033 all pairs over the reference). Val does not pick it, so this is reported, not selected.
- Soft labels is the only run where val loss keeps falling to the last epoch (0.636 → 0.618) and val accuracy is still rising at epoch 3, so it is not overfitting like the others; it also gives the best raw calibration (ECE 0.049). It may gain from more epochs.
- **Failure:** gentle fine-tuning underfits badly. With backbone lr 1e-5 and two stages frozen, train loss only drops 0.693 → 0.664 in 3 epochs and val reaches 0.556. The "overfitting after epoch 1" diagnosis was right (the other runs' train loss falls to ~0.23 while val loss rises), but this cure is far too strong. A middle setting (backbone lr 3e-5, no freezing) is untested.
- 288 px costs about 1.7× the training time per epoch and does not help val; not worth its browser cost.

**Next.** Combining soft labels + shared augmentation (+ more epochs for soft labels) on 3 seeds is the cheapest next run, but nothing here closes the 0.037 gap to 0.70; the 12 Dec checkpoint should plan for the grey-zone path unless a stronger backbone is tried.

**Results, seed 1 (5 Dec, Kaggle `keepr-ablate-a`, `keepr-ablate-b`, commit 94a14b9).** Baseline seed 1 at 4 epochs: val 0.657, test hi-agree 0.710, raw ECE 0.141.

| Change | val acc (all) | val hi-agree | test hi-agree | raw ECE | T | Verdict |
|---|---|---|---|---|---|---|
| shared pair aug | 0.657 | 0.731 | 0.738 | 0.144 | 2.71 | val flat, test +0.028 |
| gentle FT (bb lr 1e-5, 2 stages frozen, 3 ep) | 0.556 | 0.573 | 0.600 | 0.037 | 0.75 | **failure: underfits** |
| soft labels | 0.662 | 0.746 | 0.721 | 0.049 | 0.92 | best val, no overfit, calibrated |
| 288 px | 0.662 | 0.732 | 0.721 | 0.117 | 2.35 | val +0.005, slower in browser |

Read with care: one seed, and the val standard error on 1,135 pairs is about ±0.014, so every non-failure is inside noise on val. Epoch lines in the logs were matched to runs by val score and loss, since two runs share a log.

**What we learned.**
- Gentle fine-tuning is far too gentle: train loss barely moves (0.693 → 0.664) and val stays at 0.55. A backbone lr of 1e-5 under OneCycle warm-up leaves the backbone almost at ImageNet weights, and the frozen linear head on top is weaker than the frozen-feature head of D13 (0.59-0.62 val). Dropped; not retried at a higher lr because soft labels already fix the overfitting it targeted.
- Soft labels remove the overfitting signature: val loss stays flat (0.613 → 0.618) where hard-label runs rise (0.64 → 0.73), and raw ECE drops from 0.141 to 0.049 without a teacher. That is the same calibration gain the VLM teacher gave (D14), for free.
- Shared augmentation and 288 px still overfit (train loss 0.23, val loss rising), like the baseline.
- **No single change reaches val 0.70.** Our CLIP ViT-B/16 head also sits at 0.670 val (D13). Val "all pairs" includes near-50/50 votes that no model can call, so 0.70 on that metric may be close to the ceiling for this data.

**Next.** Combine soft labels + shared augmentation (and + 288 px) on seed 1 (`keepr-ablate-c`); if it holds, run 3 seeds.

## D15 · Distillation seeds 1-2 use λ = 0.5; the Qwen teacher is strongly position-biased (4 Dec 2026)

**Decision.** Distillation seeds 1 and 2 run with `weighting=none`, `lambda=0.5`, `T_teacher=1.39`, the same settings as seed 0 (`20261204_effb0kd_none_s0`). The teacher CSV is attached from the Kaggle dataset `hamxa296/keepr-qwen7b`.

**Why 0.5, not the config default 1.0.** Seed 0 already used 0.5. Changing λ now would mix two changes across seeds, so the 3-seed mean ± std would not measure one setting. λ is not tuned yet; if distillation is kept, λ gets tuned on val afterwards.

**Finding (failure to note).** On all 10,940 train pairs, Qwen2.5-VL-7B gives the same answer in both orders on only 7.3% of pairs. It picks the photo shown second 96% of the time (mean p_ab 0.23, mean p_ba 0.77). Order averaging cancels this bias, but little content signal is left (mean entropy weight 0.055 in seed 0). This is the most likely reason distillation has not improved accuracy. Consequence: the CLIP-head teacher (0.806 test, cross-fit by series) moves up in the plan for 5 Dec.

## D14 · VLM teacher and confidence-weighted distillation: one seed run, no accuracy gain shown (3–4 Dec 2026)

**Decision.** Two pieces, both following the roadmap's Method section:
- `python -m keepr.teacher label` asks a VLM (default Qwen2.5-VL-7B-Instruct, fp16, `device_map="auto"` over T4 ×2; `--load-4bit` for one T4) about each pair **in both orders**. It reads the next-token logits of "A" and "B" instead of generating text and saves `pair_id, p_ab, p_ba, seconds` (the `teacher/` contract) plus `mass_ab`/`mass_ba`, the probability share that landed on "A" or "B" at all. It appends after every pair, so a timed-out session resumes. `python -m keepr.teacher report` gives the flip-test numbers on CPU: accuracy (orders averaged), flip rate, first-shown-wins rate, accuracy on order-consistent pairs (gate ≥ 0.60), and correlation with vote_frac.
- `train.distill` in the config (`configs/distill_effb0.yaml`) adds λ · mean(w · BCE(σ(sA − sB), p^T)) to the human loss, with p^T = σ((logit p_ab + logit p_ba) / 2T) and w = 1 − H(p^T)/log 2 (see the probe result below for why log-odds and T). Pairs below `min_conf` or `min_mass`, or without a teacher label, get w = 0. With no `teacher_csv` the loss is unchanged, so existing configs and runs are unaffected.

**Order of work.** (1) Time 20 val pairs. (2) Label 300–500 val pairs and run `report`; if accuracy on order-consistent pairs is below 0.60, drop the teacher, as the checklist says. (3) Only if it passes: label the 10,940 train pairs (cost measured in step 1 decides 7B vs 3B and the image budget `--max-pixels`). (4) Train 3 seeds with `configs/distill_effb0.yaml` and compare with the baseline (0.730 ± 0.018) and the H1 bar (0.95 × 0.806 ≈ 0.766). Tune λ on val only.

**Alternatives.**
- Generate the answer text and parse "A"/"B". It gives a hard label only, no probability and no confidence weight.
- Ask once per pair. Position bias then goes straight into the labels (D13 cites up to 77.5% order-driven verdicts for a 4B VLM).
- Distil from the frozen CLIP head (0.806 test hi-agree) instead. It is cheap, but it is a different method from the paper's VLM teacher; the same `train.distill` code accepts any CSV with `pair_id, p_ab, p_ba`, so it can be an ablation.

**Probe result (Qwen2.5-VL-7B, 500 val pairs, seed 0, 4 Dec).** 1.8 s per pair (both orders, T4 ×2), 0 failures, median answer mass 0.9997.
- Accuracy with orders averaged 0.654 on all pairs, **0.755 on high-agreement pairs**; correlation with vote_frac 0.48.
- Strong position bias toward the **second** photo: first-shown-wins 0.036, flip rate 0.926. Only 37 pairs keep their verdict in both orders; on those, accuracy is 0.892, so the gate (≥ 0.60) passes, but on 7% of pairs.
- In log-odds the bias is a near-constant shift (mean −1.32, sd 0.41), so averaging the two orders' log-odds cancels it. This gives exactly the same verdicts as averaging probabilities (accuracy unchanged), but keeps the scale, so it can be calibrated. Temperature fit to vote_frac on val: **T = 1.39** (1.41 and 1.37 on two halves split by series), which the config uses.
- Even calibrated, most teacher answers are close to 50/50: mean w = 0.053, and only 32/500 pairs reach w ≥ 0.2 (accuracy 0.94 on those). So the planned `min_conf: 0.2` would discard ~94% of pairs; it is now 0.
- Because w is so small, the roadmap's entropy weighting makes the teacher term weak. `distill.weighting: none` (w = 1 for every pair; the soft target alone carries the uncertainty) is added as the alternative. Run both on the two GPUs (`entropy` with λ = 1, `none` with λ = 0.5), pick on val, then 3 seeds of the winner.
- Next to the frozen CLIP head (0.806 test hi-agree), this teacher is weaker (0.755 val hi-agree), so the CLIP-head teacher ablation above is worth a run if the VLM teacher does not help.

**Train labels (4 Dec).** All 10,940 train pairs labelled, 0 failures, 1.77 s/pair (≈5.4 h on T4 ×2). The numbers match the val probe: accuracy 0.669 (high-agreement 0.750), first-shown-wins 0.036, flip rate 0.927, 800 order-consistent pairs at 0.905, correlation with vote_frac 0.49.

**Distillation, seed 0 (4 Dec, 4 epochs, both variants in parallel on T4 ×2, about 42 min).**

| Run | val acc (all) | test hi-agree | test all | ECE raw → scaled | T |
|---|---|---|---|---|---|
| Baseline, 3 seeds (D9) | 0.657–0.673 | 0.730 ± 0.018 | 0.647 | 0.117 → 0.061 | 2.12 |
| KD entropy, λ = 1 | 0.660 | 0.679 | 0.632 | 0.038 → 0.029 | 1.04 |
| KD none, λ = 0.5 | 0.663 | 0.679 | 0.638 | 0.044 → 0.059 | 0.73 |

**Reading.**
- Val accuracy is unchanged (inside the baseline's 0.657–0.673 range), and val would pick `none` by 0.003, which is a tie.
- Test hi-agree is 0.679 for both (197/290), below the baseline mean, but one seed on 290 pairs has a sampling error of about ±0.027, and seed 0's baseline was a 10-epoch run, so there is no clean 4-epoch seed-0 comparison yet. Conclusion so far: **no accuracy gain shown; a loss is not established either.** H1 (≥ 0.766) is not reached.
- Calibration does change: raw test ECE falls from 0.117 (baseline mean) to 0.038–0.044, and the fitted temperature moves from about 2 to about 1, so the teacher term mainly stops the student from becoming overconfident. One seed only.
- Likely reason for no accuracy gain: on high-agreement pairs the teacher (0.75) is barely better than the student (0.73), every train pair already has a human label, and most teacher answers are close to 50/50.

**Seed 1 attempt (4 Dec): distillation did not run.** `20261204_effb0kd_none_s1` found no `qwen7b_train.csv` under `/kaggle/input` (the teacher dataset was not attached), so `teacher_csv` was empty and `train.py` trained without the teacher: no `distill:` line, no `distill_loss`. It is in effect a 4-epoch baseline seed-1 rerun, and it matches `20261129_effb0_s1` to within 0.001 on every metric (val 0.657, test hi-agree 0.710, ECE 0.141 → 0.079, T 2.27), so training on Kaggle is reproducible for a fixed seed. Distillation seed 1 still has to be run; the launcher command now checks that the teacher CSV was found before training.

**Next.** (1) Seeds 1 and 2 of `none`, plus the pending 4-epoch seed-0 baseline, to turn the one-seed result into a 3-seed comparison. (2) If it stays flat, the CLIP-head teacher (0.806) is the stronger candidate; its train-pair predictions must be cross-fitted (k folds by series) so the teacher is not scoring pairs it was trained on.

**Tested (mock data, CPU).** A stand-in VLM with a built-in position bias: the report shows the bias (first-shown-wins 0.83, flip rate 0.67), resuming after simulated failures works, and training with `train.distill` runs and logs the distillation loss separately. Nothing has run on the real VLM yet.

---

**3-seed result (5 Dec, Kaggle `keepr-distill-s12`, commit 51f9dfe).** Seeds 1 and 2 ran with the teacher attached (`distill:` line present, 10,940/10,940 pairs, `distill_loss` every epoch).

| Distillation (`none`, λ 0.5) | val acc (all) | test hi-agree | ECE raw → scaled | T |
|---|---|---|---|---|
| seed 0 (4 Dec) | 0.663 | 0.679 | 0.044 → 0.059 | 0.73 |
| seed 1 | 0.665 | 0.724 | 0.072 → 0.041 | 1.12 |
| seed 2 | 0.651 | 0.738 | 0.055 → 0.039 | 1.10 |
| **mean ± std** | **0.660 ± 0.008** | **0.714 ± 0.031** | 0.057 raw | |
| Baseline, 3 seeds (D9) | 0.663 ± 0.009 | 0.730 ± 0.018 | 0.117 raw | ≈ 2 |

Same-seed pairs at 4 epochs: seed 1 0.710 → 0.724, seed 2 0.734 → 0.738 (test hi-agree); val 0.657 → 0.665 and 0.658 → 0.651.

**Conclusion.** Distillation from the order-averaged Qwen teacher gives **no accuracy gain**: val is unchanged (0.660 vs 0.663) and the test difference (−0.016) is well inside the seed spread (±0.03 on 290 pairs). It does **halve raw calibration error** (ECE 0.117 → 0.057) and brings the fitted temperature from about 2 down to about 1.1, so the student comes out of training nearly calibrated. `distill_loss` rises every epoch while the total loss falls: the student moves away from the near-50/50 teacher as it fits the human labels. Given the teacher's position bias (D15), this result is expected. We keep the VLM teacher in the paper as a calibration regulariser and a negative result for accuracy, and try the CLIP-head teacher next.

## D13 · Rows 27–28: Bradley-Terry heads on cached frozen features, linear and MLP, 3 seeds (1 Dec 2026)

**Decision.** `python -m keepr.feat_head` trains a per-photo scorer on top of the cached features from D8 (no images, CPU only). P(A preferred) = sigmoid(s(fA) − s(fB)), the same setup as the fine-tuned baseline (D5). Two heads: `linear` (logistic regression on fA − fB) and `mlp` (one hidden layer of 256, GELU, dropout 0.2). Features are standardised with the mean/std of training images only; CLIP features are L2-normalised first. AdamW, lr 1e-3, 30 epochs, best epoch by val pair accuracy. `scripts/run_feat_heads.sh` runs {CLIP ViT-B/16, EfficientNet-B0} × {linear, mlp} × seeds 0–2, scores every run with `evaluate.py` (T fitted on val) and `python -m keepr.summarize` prints mean ± std next to the baseline, with each family's accuracy ÷ the best CLIP family.

**What each row measures.**
- Row 27, CLIP head: a cheap estimate of how far a large pretrained model gets. It is the reference for H1 (student ≥ 95% of CLIP).
- Row 28, frozen EffB0 head: our student's backbone without fine-tuning. Its gap to the fine-tuned baseline (0.730 ± 0.018 test hi-agree) is what fine-tuning buys.

**Alternatives.**
- A classifier on the concatenated [fA, fB]. It is not order-symmetric and gives no per-photo score for the app.
- sklearn logistic regression. Equivalent to the `linear` head, but a second code path with different regularisation; one PyTorch loop keeps both heads comparable.
- Full CLIP fine-tune (`configs/clip_vitb16_finetune.yaml`). Stronger reference, but GPU hours; kept optional until after the 4 Dec decision.
- Pick the head (linear vs MLP) on test. No: both are reported and the one we quote is chosen by val accuracy.

**Result (1 Dec, Kaggle CPU run, 3 seeds, test = 290 high-agreement pairs).**

| Run | Test hi-agree | Val acc (all pairs) | ECE raw → after T | ÷ best CLIP |
|---|---|---|---|---|
| CLIP ViT-B/16 + MLP head | 0.806 ± 0.026 | 0.670 | 0.080 → 0.081 | 1.000 |
| CLIP ViT-B/16 + linear head | 0.794 ± 0.007 | 0.665 | 0.078 → 0.062 | 0.986 |
| Frozen EffB0 + linear head | 0.734 ± 0.007 | 0.594 | 0.066 → 0.068 | 0.912 |
| Frozen EffB0 + MLP head | 0.699 ± 0.028 | 0.616 | 0.107 → 0.055 | 0.867 |
| Fine-tuned EffB0 (baseline, D9) | 0.730 ± 0.018 | 0.663 | 0.117 → 0.061 | 0.906 |

**Reading.** (1) By the val rule the quoted heads are CLIP MLP and EffB0 MLP; the EffB0 linear head scores higher on test but val picks the MLP, so we report both and do not choose on test. (2) The fine-tuned student reaches 0.906 of the CLIP-head reference, below the 0.95 bar of H1, so the plan needs distillation or a stronger student to close it. (3) Fine-tuning EffB0 raises val accuracy a lot (0.594 to 0.663) but test hi-agree is no better than the frozen linear head (0.730 vs 0.734, within noise), so fine-tuning's benefit is not shown on the headline metric. (4) Temperature scaling does not help the CLIP MLP (0.080 to 0.081). (5) Frozen CLIP is a cheap reference, not a ceiling; a full CLIP fine-tune stays optional.

**Achievements (1 Dec).**
- Rows 27 and 28 done in one CPU run of about 10 minutes: 4 head types × 3 seeds, scored with the same `evaluate.py` as the baseline. No GPU quota used.
- Reference numbers for the paper: CLIP ViT-B/16 with a frozen-feature head reaches 0.806 ± 0.026 test hi-agree (all pairs 0.736), against 0.730 ± 0.018 for the fine-tuned EffB0 student (all pairs 0.647).
- Showed the task is learnable from frozen features alone, and that a cheap, reproducible reference exists for H1.
- The pipeline is reusable: any new backbone's cached features can be scored with one command.

**Failures and corrections (1 Dec).**
- H1 not met: the student is at 0.906 of the best CLIP head, below the 0.95 bar. This is a result, not a bug, and it motivates the teacher step (rows 30–32 and distillation).
- Unexplained: fine-tuning raised val accuracy (0.594 to 0.663) but test hi-agree did not move (0.730 vs 0.734 frozen linear). Test has 290 pairs and the std is about 0.02, so this may be noise. Not investigated yet.
- Temperature scaling did not improve the CLIP MLP head (ECE 0.080 to 0.081).
- Process: my first draft ran every image on every step and took 5 minutes on fake data; fixed before the real run. My decision number collided with the ONNX thread's D12, so this entry is D13. I told hamza the CLIP all-pairs accuracy was in the baseline's range; it is not (0.736 vs 0.647), corrected the same day.
- Frozen CLIP is a lower bound on CLIP, not a ceiling; a full fine-tune was not run.

**Options to close the H1 gap (not started).** (1) VLM-teacher distillation, the plan's main route (rows 30–32 first). (2) Train the student on soft labels (`train.soft_labels=true`), already supported. (3) A stronger or differently pre-trained student backbone (the DINOv2-S ablation in the roadmap, or CLIP-initialised). (4) Tune the student recipe (learning rate, epochs, augmentation); seed 0 peaked at epoch 1, so training is fragile. (5) Report the gap honestly and reframe H1 against the cheap reference.

**Caveat.** Frozen-feature CLIP is a lower bound on what CLIP can do. If our student beats it, H1 is only shown against this cheap version, and the paper must say so.

---

## D12 · Browser model: per-photo scorer, INT8 weights-only (4.3 MB, no accuracy loss) (1 Dec 2026)

**Decision.** `python -m keepr.export` exports the Scorer s(x) of seed 0 (`results/baseline_effb0/20261129_effb0_s0/best.pt`) to ONNX (opset 17, input `input` [N,3,224,224], output `score` [N]), not the Siamese wrapper. The app scores each photo once and turns two scores into P(A preferred) = sigmoid((sA − sB) / T), with T = 1.49 from the seed's `metrics.json`, written to `keepr_scorer.json` next to the model. Every INT8 variant is scored on the 483 test pairs against PyTorch FP32 in the same run, so the accuracy drop is measured, not assumed. The result and the shipped variant are below.

**INT8 variants built (all ~4.3–4.9 MB vs 16 MB FP32):**
- *Weights only* (`int8_weights`): int8 weights with a per-output-channel scale, FP32 maths. Smallest error (rounding of weights only), no calibration data.
- *Dynamic* (`int8_dynamic`, ONNX Runtime `quantize_dynamic`): activations quantised on the fly. Turns convs into ConvInteger, which onnxruntime-web runs about 3–4× *slower* than FP32 (node wasm, 1 thread: 338 vs 92 ms) and with a large score error on test inputs. Kept only as a measured negative result.
- *Static QDQ, per-channel* (`int8_static_minmax`, `int8_static_percentile`): weight and activation ranges from 300 train-split photos (never test). The textbook choice for convnets on server CPUs, but EfficientNet's depthwise convs and SiLU make it the lossiest kind of INT8 that still runs fast, and in wasm it was not faster than FP32 in our first check (92 vs 92 ms).

**Why export only s(x).** For a burst of n photos the app needs n forward passes, not n(n−1)/2 pair passes, and the score is what the Bradley-Terry model already defines.

**Preprocessing fix.** The app's tensor helper used the ImageNet recipe (short side 256, crop 224). Our model was trained and evaluated with short side 224, crop 224 (`src/keepr/data.py`). The Keepr models now use 224/224 in the app; only the MobileNet placeholder keeps 256.

**Smoke checks (cloud box, not paper numbers).** ONNX FP32 matches PyTorch to 5e-6. All variants load and run in onnxruntime-web (Chromium, wasm). Cloud CPU timings swung 36–100 ms for the same model, so the speed number for the report comes from hamza's laptop `/speed` run.

**Result (Kaggle CPU run, commit fd7ae67, 483 test pairs / 290 high-agreement, 1 Dec 2026).**

| Variant | Size | Hi-agree acc | All pairs | ECE | Same pick as PyTorch | Mean \|score error\| |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 16 MB | 0.741 | 0.654 | 0.069 | 100% | 0 |
| ONNX FP32 | 16.0 MB | 0.741 | 0.654 | 0.069 | 100% | 3e-6 |
| **INT8 weights only (shipped)** | **4.3 MB** | **0.752** | **0.663** | 0.087 | 94.6% | 0.18 |
| INT8 static, percentile | 4.9 MB | 0.714 | 0.619 | 0.100 | 77.0% | 0.65 |
| INT8 static, minmax | 4.9 MB | 0.624 | 0.565 | 0.137 | 57.1% | 3.41 |
| INT8 dynamic | 4.3 MB | 0.452 | 0.462 | 0.147 | 52.2% | 3.49 |

**Decision: the app ships INT8 weights-only.** It is 3.7× smaller with no accuracy loss (+1.0 point, i.e. 3 of 290 pairs, which is within noise, not a real gain). Its ECE goes up slightly (0.069 → 0.087), so the app keeps the temperature from FP32 and we re-check calibration if the app's confidence is reported in the paper. Full activation INT8 breaks this model: dynamic is at chance, minmax static loses 12 points, and even percentile static loses 3 points. This matches the known problem of quantising EfficientNet (depthwise convs, SiLU, wide activation ranges). Recovering it would need quantisation-aware training, and that is not worth it, because INT8 maths is not faster in onnxruntime-web anyway.

**Browser speed (hamza's laptop, `/speed`, wasm multi-threaded, 50 synthetic photos, 1 Dec 2026).** INT8 weights-only: **63.2 ms per photo** on average including resize and normalisation (51.1 ms inference only, median 63.9, p95 73.7). That is within the checklist target of 100 ms, and about 3× the 21.7 ms of the MobileNetV3-Small placeholder (EfficientNet-B0 does about 7× more compute). A 20-photo burst is scored in about 1.3 s.

*Note:* PyTorch FP32 scores 0.741 here vs 0.745 in the training run's `metrics.json`. That is 1 pair of 290, from fp16 autocast at training-time inference vs FP32 here. The 0.741 is the right reference for the export comparison.

**For the paper:** "the deployed model is INT8 (weights), 4.3 MB, with test accuracy unchanged vs FP32; activation quantisation (static/dynamic PTQ) cost 3–29 points". This is a useful negative result for H-on-device.

---

## D11 · Baseline checkpoints go in git (1 Dec 2026)

**Decision.** The 3 baseline checkpoints (`results/baseline_effb0/<run>/best.pt`, 16 MB each) are committed to the repo, through a narrow `.gitignore` exception. Every other run output still stays out of git.

**Why.** Teammates need a checkpoint for the Day 3 ONNX export. Getting it from git takes a `git pull`, with no Kaggle sharing step. Each file is far below GitHub's 100 MB limit.

**Alternatives.** Kaggle only (`hamxa296/keepr-checkpoints`, which stays up as a copy), or Git LFS (an extra tool for everyone to install).

**Cost.** About 49 MB stays in the git history for good. Don't commit future checkpoints the same way without thinking: the history only grows.

---

## D10 · Face check scans the photo in zoomed-in tiles (1 Dec 2026)

**Problem.** On hamza's own photos, `/faces` found zero faces in group shots with many people. BlazeFace short range squeezes the whole photo into a 128×128 input, so a face that is 3% of the photo's width ends up 3–4 px wide and is invisible to it. A synthetic 24-person grid (faces about 50 px in an 1800×1200 image) reproduced it: 0 of 24 faces found. A close-up portrait was fine.

**Decision.** Run the detector on the whole photo plus overlapping square tiles (½ and ¼ of the short side, 25% overlap), at full resolution, then map boxes back and merge duplicates (intersection over the smaller box ≥ 0.5). On the same grid, 24 of 24 faces were found. The portrait still shows exactly 1 face.

**Follow-up (same day).** On hamza's photos, the tiles produced false boxes at 50–66% on plain textures (curtains, a wall, a dark dress, a shirt). A zoomed-in patch of texture looks enough like a face to BlazeFace. Tile hits now need a score of at least 0.8, while whole-photo hits keep the 0.5 cutoff. The grid still scores 24 of 24, and 3 of hamza's 5 false-positive screenshots now show nothing. The other 2 are already zoomed-in crops, so they are harder than his real photos.

**Alternatives.**
- The BlazeFace full-range model. MediaPipe Tasks does not ship a ready-to-use version of it.
- A bigger detector (RetinaFace or YOLO-face exported to ONNX). That's more accurate, but it's a new model to export, ship and time in the browser.

**Cost.** Detection takes about 1 s per photo instead of about 60 ms (around 30 detector calls per photo). That's fine for a feasibility check. For the real app, faces only need detecting once per photo, and the tile grid can shrink or run only when the whole-photo pass finds nothing.

---

## D9 · Baseline seed 0 result; cut training to 4 epochs (29 Nov 2026)

**Result (run 20261129_effb0_s0, commit fe35259, one T4, 10 epochs, about 42 min).** On test (official Phototriage val, 483 pairs):
- High-agreement accuracy **0.745** (290 pairs), all-pairs accuracy 0.656.
- ECE 0.071, dropping to **0.054** after temperature scaling (T = 1.49, fitted on val). NLL 0.647 → 0.625.
- Accuracy at 70% coverage 0.699. Pearson correlation of p with vote_frac 0.48.

Best val accuracy was 0.673, at epoch 1. After that, train loss kept falling (0.49 → 0.07) while val loss rose (0.62 → 1.08). That's clear overfitting from epoch 2 onward, and best.pt (epoch 1) is what the numbers above come from.

**Decision.** Set `train.epochs` to 4 in `configs/baseline_effb0.yaml` for seeds 1 and 2, and rerun seed 0 with the same setting so all three seeds share one config.

**Alternatives.**
- Keep 10 epochs. Epochs 2–9 cost about 33 minutes of quota and produce nothing, because best.pt is chosen at epoch 1 anyway.
- Add stronger regularisation (more augmentation, label smoothing, soft labels, freezing early layers). That's worth an ablation later, but it changes the method. The feasibility baseline should stay simple.

**Seeds 1 and 2 (29 Nov, 4 epochs, commit 5c2fa1d, run in parallel on T4 ×2, about 33 min).** High-agreement test accuracy was 0.710 (s1) and 0.735 (s2). Test ECE was 0.140 → 0.079 after scaling (T = 2.27) for s1 and 0.141 → 0.050 (T = 2.59) for s2. With 2 jobs sharing 4 CPUs, each epoch took about 480 s (versus 245 s alone), so image decoding is the bottleneck. Across 3 seeds, high-agreement accuracy is **0.730 ± 0.018** (mean ± sample std) and test ECE is 0.117 ± 0.041 before temperature scaling and 0.061 ± 0.016 after (T = 2.12 ± 0.56, fitted on val per seed). T > 1 on every seed, so the raw model is consistently overconfident. Per-run rows are in `results/results_sheet.csv`. Seed 0 used 10 epochs (best at epoch 1) while seeds 1 and 2 used 4, so seed 0 should be rerun at 4 epochs before the number is final. *Done 5 Dec (D27): the 4-epoch seed 0 replaces it; the 3-seed baseline is now test hi 0.714 ± 0.019, val hi 0.712.*

**What it gives us.** Each seed costs about 17 minutes instead of 42, so all 3 seeds fit in one T4 ×2 session. That's enough budget left for the feature cache and the CLIP head. T = 1.49 shows the raw model is overconfident, which supports the calibration story in the paper.

## D8 · Feature cache: frozen EfficientNet-B0 (1280-d) and CLIP ViT-B/16 (512-d projected), fp16 .npy (29 Nov 2026)

**Decision.** `python -m keepr.features --backbone {efficientnet_b0|clip_vitb16}` runs each of the 12,522 unique images in pairs.csv through a frozen pretrained backbone once. It saves `feats/<backbone>.npy` (float16) plus a `_index.csv`. EfficientNet-B0 uses timm ImageNet weights with pooled features. CLIP uses `openai/clip-vit-base-patch16` from Hugging Face and takes the 512-d projected image embedding. Both use the same eval crop as the student (resize 224, centre crop 224), each with its model's own normalisation.

**Alternatives.**
- Fine-tune CLIP end to end now. That's the strongest baseline, but it costs hours of T4 time and needs fp16 tricks. The roadmap defers it until after the decision.
- Use CLIP's pre-projection 768-d token. That isn't the space CLIP was trained to compare images in. The 512-d projection is the standard "CLIP features" baseline and matches the contract.
- Use open_clip instead of Hugging Face. It's an extra pip install on every session, whereas transformers ships with Kaggle images.
- Save float32. That doubles the size for no accuracy gain in a linear or MLP head.

**What it gives us.** A pair head on cached features trains in minutes on CPU, with no GPU quota. The CLIP head gives the H1 denominator (student accuracy ÷ CLIP-baseline accuracy) on the same split. The EfficientNet features let anyone train a head on a laptop and compare it with the fine-tuned student, which shows how much fine-tuning adds. The cache runs on the idle second T4 while the baseline trains on the first.

## D7 · Evaluation protocol: high-agreement accuracy as the headline, symmetric ECE, temperature fit on val (28 Nov 2026)

**Decision.** `python -m keepr.evaluate --pred <test preds> --val <val preds>` reports:
- **Headline:** accuracy on high-agreement pairs (vote_frac > 0.7 or < 0.3). This is the official Phototriage `test.m` protocol.
- **Calibration:** accuracy on all pairs, ECE (15 bins), NLL and Brier.
- **Ranking quality:** accuracy at 100/90/80/70% coverage, AURC, and Pearson/Spearman correlation of p against vote_frac.

A single temperature T is fitted on val by minimum NLL and applied to test. The tool reports metrics before and after scaling and saves `reliability.png`, `reliability_scaled.png` and `risk_coverage.png`.

**Alternatives.**
- Plain accuracy over all pairs as the headline. Pairs with near-50/50 votes are coin flips even for humans, so this understates the model and doesn't match published numbers. We still report it.
- ECE on p(A) directly, with 15 bins over [0, 1]. That depends on which photo happens to be listed as "A". Using confidence = max(p, 1−p) over [0.5, 1] doesn't, and it matches how the app uses the score: "how sure are we this is the keeper?"
- Fit T on test, or use Platt scaling or isotonic regression. Fitting on test leaks test data. Platt and isotonic have more parameters and can change the ranking. Temperature scaling has one parameter and leaves accuracy and the order of pairs unchanged, so any change in calibration is purely a calibration change.

**Sanity checks run.** Random predictions on our test split give 0.503 high-agreement accuracy, as expected. Deliberately overconfident synthetic predictions (logits ×4) give T = 4.9 fitted on val; test ECE drops from 0.153 to 0.058 and accuracy is unchanged.

**What it gives us.** Every scorecard number and both feasibility-week plots come from one CPU command. It costs no Kaggle quota, and the protocol is defined once, so all seeds and baselines are scored the same way.

## D6 · pairs.csv: official val becomes our test; it's generated, not committed (28 Nov 2026)

**Decision.** `python -m keepr.make_pairs --root <Phototriage folder>` builds `data/processed/pairs.csv` in a few seconds.
- **test** = Phototriage's official *val* split: 195 series, 483 pairs, 290 of them high-agreement.
- **val** = 10% of the official *train* series, held out by series with seed 0: 456 series, 1,135 pairs.
- **train** = the rest of official train: 4,104 series, 10,940 pairs.
- `vote_frac` is Phototriage's preference ratio for photo 1 over photo 2. `label` = vote_frac > 0.5 (92 exact ties count as 0). `high_agreement` = vote_frac > 0.7 or < 0.3, the same rule as the official `test.m`. `n_votes` = how many raters saw the pair (median 5).

**Alternatives.**
- Use the official *test* split. Its labels were never released (scoring was by benchmark server), so we can't evaluate on it.
- Split official train into train/val/test ourselves. Our numbers would then not be comparable with Chang 2016 and later papers, which report on the official val pairs.
- Use the official val as validation too. Then we'd be tuning on our own test set.
- Commit pairs.csv to the public repo. Phototriage's terms aren't recorded yet (B's task), so we don't republish derived labels. The script is versioned and deterministic (checked: two runs give byte-identical files), which gives us the same reproducibility.
- Derive raw per-rater vote fractions from `reviews_trainval/*.json`. We tried it: the LEFT/RIGHT field doesn't line up with the compareID order (correlation with vote_frac ≈ 0), so we only use those files for `n_votes`.

**What it gives us.** It unblocks training today. The test set is the standard benchmark, so our pair accuracy is directly comparable with published numbers. Every teammate gets the same split from the same commit.

## D5 · Baseline training: Siamese Bradley-Terry with hard labels, fp16, resumable (28 Nov 2026)

**Decision.** `python -m keepr.train` trains a shared-weight EfficientNet-B0 scorer s(x). The pair logit is s(A) − s(B), trained with BCE against the majority label. A and B go through the network in one concatenated batch. On GPU it uses fp16 autocast with a GradScaler, AdamW and a OneCycle schedule. It saves `last.pt` every epoch and resumes automatically. `best.pt` is chosen by validation pair accuracy. Predictions follow the `preds/` contract.

**Alternatives.**
- Regress an absolute score per photo. Phototriage only gives pairwise preferences, so there's no absolute target.
- Concatenate both images into one classifier. That gives no per-photo score, so nothing can be exported to the app, and it isn't order-symmetric.
- Use soft labels (vote fraction) by default. They might calibrate better, but they change two things at once. So they're off by default and available as `train.soft_labels=true` for an ablation.
- Two separate forward passes for A and B. That gives BatchNorm different batch statistics for the two sides. One concatenated pass keeps them consistent.

**Why.** The sigmoid of a score difference is exactly the Bradley-Terry model in our method. The per-photo scorer is the module we export to ONNX for the browser. fp16 is required on the T4 (no bf16). Resuming protects runs from the 12-hour Kaggle limit.

**What it gives us.** The Day 2 baseline (seed 0) and seeds 1 and 2 come from the same command with only `seed` and `run_name` changed. The val predictions feed B's calibration work directly.

## D4 · Kaggle notebooks are thin launchers that clone the repo (28 Nov 2026)

**Decision.** We keep one Kaggle notebook, `notebooks/kaggle_launcher.ipynb`. It holds no project code. It clones `hamxa296/keepr` from GitHub at a ref we set (a branch, tag or commit), prints the commit hash, installs the package and runs one script command. All code lives in `src/keepr/` and `configs/`.

**Alternatives.**
- Write code inside Kaggle notebooks, then download and re-upload them. There's no real history, it's easy to lose track of which version produced which number, and merging teammates' work is painful.
- Kaggle's own GitHub link (File → Link to GitHub) saves notebook versions to GitHub. That only versions the notebook. The code inside it still isn't a reusable package, and pushing from three accounts gets messy.
- Upload the code as a Kaggle dataset. That adds an extra publish step every time the code changes, and still has no diffs.

**Why this one.** Git stays the single source of truth. Kaggle is just the place that runs the code. The repo is public, so cloning needs no token.

**What it gives us.** Every result traces back to a commit (`KEEPR_COMMIT` is printed and written to `/kaggle/working/KEEPR_COMMIT.txt`, then copied into the results sheet). All three teammates run identical code. The paper's reproducibility claim is simply "commit X, config Y".

## D3 · Runs are started by hand in the Kaggle editor, not pushed from the CLI (28 Nov 2026)

**Decision.** hamza uploads and runs the notebooks. Claude writes notebooks and scripts into the repo but does not push Kaggle runs.

**Evidence.** A test script pushed with `kaggle kernels push --accelerator NvidiaTeslaT4` at 17:16 UTC was still `QUEUED` at 17:29 UTC (13+ minutes and counting). At the same moment, hamza could open an interactive T4 session immediately. Background runs (CLI pushes and "Save & Run All") go through a separate queue that can wait, which matches the wait a teammate reported.

**Alternatives.** Keep pushing from the CLI and accept the queue. That's fine for overnight jobs, but too slow for the debugging loop this week.

**What it gives us.** Fast iteration during feasibility week. For long runs, "Save & Run All" is still an option; expect to wait in the queue first.

## D2 · Kaggle CLI on hamza's laptop for data and monitoring (28 Nov 2026)

**Decision.** Kaggle CLI 2.2.5, signed in on hamza's laptop, is used to upload and inspect datasets (e.g. `hamxa296/phototriage-keepr`) and to download outputs. It is not used for launching GPU runs (see D3).

**Why.** Uploading datasets through the browser is slow and error-prone for thousands of images. The CLI makes uploads and downloads scriptable.

## D1 · Kaggle-only GPU compute (28 Nov 2026)

**Decision.** All GPU work runs on Kaggle T4 ×2 (16 GB each, about 30 GPU-hours a week per teammate, 90 in total). The lab RTX A2000 is optional and nothing depends on it.

**Alternatives.** An RTX 4090 (not available), or the lab A2000 (not confirmed as of 28 Nov).

**Why.** It's the only compute guaranteed this week. Everything in the feasibility plan fits on a T4: the EfficientNet-B0 student, the CLIP feature cache, and Qwen2.5-VL-7B in fp16 across both GPUs or in 4-bit on one.

**What it gives us / constraints.** No bf16 on T4, so use fp16 autocast with a GradScaler. Sessions are capped at 12 hours, so checkpoint every epoch. Run two jobs per session (one per GPU), since the quota counts session time. Details are in [compute.md](compute.md).

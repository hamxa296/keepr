# Keepr app

Next.js browser app, owned by C. Everything runs on the device: no photo leaves the browser.

**The app (`/`).** Drop in photos or a folder (or press "Try sample photos"). Each photo is scored
once by the shipped model (score + `embed`, onnxruntime-web in its own worker, so the page stays
responsive). Photos are grouped into bursts (D18/D19). Each burst gets **Best** or **Not sure**
(calibrated P(top beats runner-up) < 0.60), and faces with closed eyes are flagged. Tap photos to keep
or skip, then download the kept ones as a zip. Nothing is uploaded.

**Video (`/video`).** Pick a short clip: Keepr reads about 30 frames, drops repeats and blurry frames, ranks the
rest with the same scorer and shows the top 3 (closed eyes flagged). Save any frame as a full-resolution JPEG. Same
steps as `scripts/best_frame.py`; results and limits in D38.

**Lab (`/lab`).** The feasibility-week checks:

| Page | Checklist task |
|---|---|
| `/faces` | Day 1: MediaPipe face detection on 20 of your own photos, boxes drawn on the faces |
| `/onnx` | Day 1: "hello world" ONNX, a pretrained MobileNet running with onnxruntime-web |
| `/speed` | Day 2: browser speed test, average ms per photo over 50 photos (Day 3: pick the real model) |
| `/rank` | Day 3: our trained scorer ranks a burst you pick and marks the Best photo |

Burst grouping (row 33) moved from `/bursts` into the main page (D26).

## Swap in a new model

The app loads whatever `public/models/keepr_scorer.json` names under `files.int8_weights`, with that
file's preprocessing size and temperature. To ship a new checkpoint (same `Scorer` architecture):

```bash
python -m keepr.export --ckpt results/<run>/best.pt     # rewrites the .onnx files and keepr_scorer.json
```

No app code changes. Put the run's `metrics.json` (with `temperature`) next to `best.pt`, or the app
falls back to T = 1 and the Best/Not sure split will be off.

## Tests

```bash
npm test                                   # unit tests: grouping, verdicts, default keeps (node:test)
npm run build && npm start                 # then, in another terminal:
npm i --no-save playwright && npx playwright install chromium   # once
node tests/e2e.mjs http://localhost:3000   # end-to-end on the sample photos, writes docs/figures/app/*.png
```

Screenshots are in `docs/figures/app/` (Playwright, deviceScaleFactor 2). The sample photos in
`public/demo/` come from `python scripts/make_demo_bursts.py` (see `public/demo/README.md`).

## Run it

```bash
# 1. Export the models (from the repo root, with the Python env from the main README)
python -m keepr.export                      # our scorer: FP32 + INT8 into app/public/models (D12)
python scripts/export_mobilenet.py          # placeholder: app/public/models/mobilenet_v3_small.onnx

# 2. Start the app
cd app
npm install                                 # also copies the wasm runtimes and the face model into public/
npm run dev                                 # http://localhost:3000
```

`npm install` runs `scripts/setup-assets.mjs`, which copies the onnxruntime-web and MediaPipe
wasm files into `public/ort/` and `public/mediapipe/` (same version as installed) and downloads
`blaze_face_short_range.tflite` and `face_landmarker.task` (closed-eye check) into `public/models/`. Rerun it with `npm run setup-assets`.
None of these files, nor any `.onnx`, are committed.

Splitting bursts by person (D34) needs the face-ID model: run `python app/scripts/get_face_model.py`
once from the repo root (downloads InsightFace buffalo_s, keeps MobileFaceNet `w600k_mbf`, writes
`public/models/face_embed.onnx`, 3.5 MB INT8). Its licence is non-commercial research only. Without
it the app works and groups bursts as before.

## Notes

- The dev server sends COOP/COEP headers (`next.config.ts`), so onnxruntime-web runs
  multi-threaded wasm. That is what a real deployment would ship, so the speed test measures it.
- `/speed` takes up to 50 photos; with none picked it runs on 50 synthetic images. The Model URL
  field lists the Keepr scorer variants and the placeholder, or takes any URL under `/models/`.
- The static INT8 variants need calibration photos, so they only come from the Kaggle run
  (`--pairs`, see `src/keepr/export.py`); copy them into `public/models/` to time them.
  It also offers WebGPU where the browser has it. Copy puts the row on the clipboard,
  tab-separated, ready to paste into the scorecard.
- The main page needs a model exported after 5 Dec: `python -m keepr.export` now adds a second output,
  `embed` (pooled features), used for grouping. The score output is unchanged. With an older file
  the page still works but groups by colour layout only, and says so.
- BlazeFace short range is tuned for faces within about 2 m of the camera (selfies, portraits).
  Small faces in wide group shots can be missed; note that when you report the 20-photo check.
- This is Next.js 16: read `node_modules/next/dist/docs/` before changing framework code
  (see `AGENTS.md`).

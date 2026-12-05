# Keepr app

Next.js browser app, owned by C. Everything runs on the device: no photo leaves the browser.

It will load `models/<run>_int8.onnx`, group photos into bursts by embedding similarity, score
every pair in a burst, and show a "Best" badge or "Not sure" when calibrated confidence is
below the threshold. For feasibility week it holds the three role-C checks:

| Page | Checklist task |
|---|---|
| `/faces` | Day 1: MediaPipe face detection on 20 of your own photos, boxes drawn on the faces |
| `/onnx` | Day 1: "hello world" ONNX, a pretrained MobileNet running with onnxruntime-web |
| `/speed` | Day 2: browser speed test, average ms per photo over 50 photos (Day 3: pick the real model) |
| `/rank` | Day 3: our trained scorer ranks a burst you pick and marks the Best photo |
| `/bursts` | Burst grouping + "Best" badge: groups a camera roll into bursts, Best or Not sure in each (D18) |

Screenshots are in `docs/figures/app/` (Playwright, deviceScaleFactor 2). The demo bursts come from
`python scripts/make_demo_bursts.py` (scikit-image sample photos, synthetic blur/noise/exposure).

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
`blaze_face_short_range.tflite` into `public/models/`. Rerun it with `npm run setup-assets`.
None of these files, nor any `.onnx`, are committed.

## Notes

- The dev server sends COOP/COEP headers (`next.config.ts`), so onnxruntime-web runs
  multi-threaded wasm. That is what a real deployment would ship, so the speed test measures it.
- `/speed` takes up to 50 photos; with none picked it runs on 50 synthetic images. The Model URL
  field lists the Keepr scorer variants and the placeholder, or takes any URL under `/models/`.
- The static INT8 variants need calibration photos, so they only come from the Kaggle run
  (`--pairs`, see `src/keepr/export.py`); copy them into `public/models/` to time them.
  It also offers WebGPU where the browser has it. Copy puts the row on the clipboard,
  tab-separated, ready to paste into the scorecard.
- `/bursts` needs a model exported after 5 Dec: `python -m keepr.export` now adds a second output,
  `embed` (pooled features), used for grouping. The score output is unchanged. With an older file
  the page still works but groups by colour layout only, and says so.
- BlazeFace short range is tuned for faces within about 2 m of the camera (selfies, portraits).
  Small faces in wide group shots can be missed; note that when you report the 20-photo check.
- This is Next.js 16: read `node_modules/next/dist/docs/` before changing framework code
  (see `AGENTS.md`).

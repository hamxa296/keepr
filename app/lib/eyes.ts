// Closed-eye check in the browser, same method as the face pseudo-labels (src/keepr/face_labels.py, D20):
// MediaPipe FaceLandmarker, eye aspect ratio (EAR) from the 6-point eye landmarks in pixels, both eyes
// averaged, eyes open when EAR >= 0.204 (fit on CEW closed vs CelebA open faces). A blurred face gives a
// low EAR too (the landmarker cannot see the lids), so faces whose 112-px crop has Laplacian variance
// below 116.8 (the D20 "sharp" threshold) are skipped instead of flagged. Smiles: mean of the
// mouthSmileLeft/Right blendshapes >= 0.3378 (fit on CelebA Smiling, D20). The burst pick uses these
// counts before image quality (lib/review.ts, D33).
import type { FaceDetector, FaceLandmarker } from "@mediapipe/tasks-vision";
import { shrink } from "@/lib/images";
import { type Box, createFaceDetector, detectNear, detectTiled } from "@/lib/facedetect";
import { alignFace } from "@/lib/faceid";

export const EAR_OPEN = 0.204;
export const SHARP_MIN = 116.8;
export const SMILE_MIN = 0.3378;
const CROP = 112;
const LEFT_EYE = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE = [362, 385, 387, 263, 373, 380];
const LOCAL_MODEL = "/models/face_landmarker.task";
const REMOTE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

/** faces: sharp faces checked; closed / smiles: of those, eyes closed / smiling; blurry: faces too
 * blurred to check (faces + blurry = every face big enough to judge) */
export type Eyes = { faces: number; closed: number; blurry: number; smiles: number };

/** MediaPipe's wasm prints its INFO/WARNING log lines through console.error, which the Next.js dev
 * overlay counts as "Issues". Drop only those lines; real errors still go through. */
function quietMediaPipeLogs() {
  const w = window as unknown as { __keeprQuiet?: boolean };
  if (w.__keeprQuiet) return;
  w.__keeprQuiet = true;
  for (const level of ["error", "warn", "info", "log"] as const) {
    const orig = console[level].bind(console);
    console[level] = (...args: unknown[]) => {
      const first = typeof args[0] === "string" ? args[0] : "";
      if (/^(INFO: |WARNING: |[IWE]\d{4} \d{2}:\d{2}:\d{2})/.test(first) && !/^E\d{4}/.test(first)) return;
      orig(...args);
    };
  }
}

export async function createEyeChecker(): Promise<FaceChecker> {
  quietMediaPipeLogs();
  const { FaceLandmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
  const local = await fetch(LOCAL_MODEL, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  const det = await createFaceDetector();
  const lm = await FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: local ? LOCAL_MODEL : REMOTE_MODEL, delegate: "CPU" },
    runningMode: "IMAGE",
    numFaces: 3,
    outputFaceBlendshapes: true,
    minFaceDetectionConfidence: 0.5,
  });
  return { lm, det };
}

type Pt = { x: number; y: number };
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

export function ear(pts: Pt[], idx: number[]) {
  const p = idx.map((i) => pts[i]);
  return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * dist(p[0], p[3]) + 1e-6);
}

export type FaceChecker = { lm: FaceLandmarker; det: FaceDetector };

/** Faces are found with tiled BlazeFace on the photo shrunk to this long side (`work`, shared with the
 * scorer), then each face is re-read from the full-resolution photo. */
export const DETECT_SIDE = 1024; // a 1/6 tile of a 4:3 photo is then 128 px, BlazeFace's own input size
/** Each face is cut out with this much context around its box and meshed at FACE_CROP px. */
const MARGIN = 2.2;
const FACE_CROP = 256;
/** Faces narrower than this (px in the original photo) are skipped: too few pixels for eye landmarks. */
const MIN_FACE_PX = 40;
/** Background faces (bystanders) narrower than this share of the largest face are not judged. */
const MAIN_FACE_SHARE = 0.4;

export function checkEyes(fc: FaceChecker, bmp: ImageBitmap): Eyes {
  return checkFaces(fc, bmp, shrink(bmp, DETECT_SIDE), false).eyes;
}

/** Eye/smile/blur counts for every main face, plus (when asked) an aligned ArcFace crop of every sharp
 * face for the person split (lib/faceid.ts). Faces are found with tiled BlazeFace first (D35), because
 * the FaceLandmarker's own detector misses faces that are small in the frame (full-body, group and
 * stage shots); each face is then meshed on its own zoomed-in crop of the full-resolution photo.
 * Blurred faces get no crop: blur pulls same-person similarity down toward the cut-off (0.37 on the
 * blurred demo shots vs 0.96+ sharp), so they would cause false splits. */
export function checkFaces(
  fc: FaceChecker,
  bmp: ImageBitmap,
  work: OffscreenCanvas,
  wantCrops: boolean,
  hint: Box[] = [],
): { eyes: Eyes; crops: Float32Array[]; boxes: Box[]; ms: { find: number; mesh: number } } {
  const t0 = performance.now();
  const k = work.width / bmp.width;
  type Found = { box: Box; c: OffscreenCanvas; pts: Pt[]; orig: Pt[]; smile: number; cx: number; cy: number; width: number };
  const found: Found[] = [];
  // Shots in a burst look alike, so first look where the faces were in the previous photo (hint, as
  // fractions of the photo's width and height); only if that finds fewer faces, search everywhere (D36).
  const scaled = (b: Box, fx: number, fy = fx) => ({ ...b, x: b.x * fx, y: b.y * fy, w: b.w * fx, h: b.h * fy });
  let boxes = hint.length ? detectNear(fc.det, work, hint.map((b) => scaled(b, work.width, work.height))) : [];
  if (boxes.length < hint.length || !boxes.length) boxes = detectTiled(fc.det, work, { stopAtFirstHit: true });
  const t1 = performance.now();
  for (const b of boxes) {
    const side = (Math.max(b.w, b.h) * MARGIN) / k;
    const bx = (b.x + b.w / 2) / k, by = (b.y + b.h / 2) / k;
    const c = new OffscreenCanvas(FACE_CROP, FACE_CROP);
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, bx - side / 2, by - side / 2, side, side, 0, 0, FACE_CROP, FACE_CROP);
    const res = fc.lm.detect(c as unknown as HTMLCanvasElement);
    // the meshed face nearest the crop centre is the one BlazeFace found
    let best = -1, bestD = Infinity;
    for (const [i, marks] of res.faceLandmarks.entries()) {
      const d = Math.hypot(marks[1].x - 0.5, marks[1].y - 0.5);
      if (d < bestD) [best, bestD] = [i, d];
    }
    if (best < 0 || bestD > 0.25) continue; // BlazeFace false positive, or a face the mesh can't read
    const pts = res.faceLandmarks[best].map((m) => ({ x: m.x * FACE_CROP, y: m.y * FACE_CROP }));
    const xs = pts.map((p) => p.x);
    const width = ((Math.max(...xs) - Math.min(...xs)) * side) / FACE_CROP;
    const cx = bx + ((pts[1].x - FACE_CROP / 2) * side) / FACE_CROP, cy = by + ((pts[1].y - FACE_CROP / 2) * side) / FACE_CROP;
    if (found.some((f) => Math.hypot(f.cx - cx, f.cy - cy) < 0.5 * Math.max(f.width, width))) continue; // same face twice
    const bs = res.faceBlendshapes?.[best]?.categories ?? [];
    const sm = bs.filter((x) => x.categoryName.startsWith("mouthSmile")).map((x) => x.score);
    const toOrig = (p: Pt) => ({ x: bx - side / 2 + (p.x * side) / FACE_CROP, y: by - side / 2 + (p.y * side) / FACE_CROP });
    found.push({ box: scaled(b, 1 / work.width, 1 / work.height), c, pts, orig: pts.map(toOrig), smile: sm.length ? sm.reduce((a, v) => a + v, 0) / sm.length : 0, cx, cy, width });
  }
  const largest = Math.max(0, ...found.map((f) => f.width));
  const crops: Float32Array[] = [];
  const kept: Box[] = [];
  let faces = 0, closed = 0, blurry = 0, smiles = 0;
  for (const f of found) {
    if (f.width < MIN_FACE_PX || f.width < MAIN_FACE_SHARE * largest) continue;
    kept.push(f.box);
    // sharpness straight from the original pixels (one resample to 112 px, as in face_labels.blur_var)
    const xs = f.orig.map((p) => p.x), ys = f.orig.map((p) => p.y);
    const x0 = Math.max(0, Math.min(...xs)), y0 = Math.max(0, Math.min(...ys));
    const w = Math.min(bmp.width, Math.max(...xs)) - x0, h = Math.min(bmp.height, Math.max(...ys)) - y0;
    if (w < 1 || h < 1) continue;
    if (sharpness(bmp, x0, y0, w, h) < SHARP_MIN) {
      blurry++;
      continue;
    }
    faces++;
    if (wantCrops) crops.push(alignFace(f.c, f.pts));
    if ((ear(f.pts, LEFT_EYE) + ear(f.pts, RIGHT_EYE)) / 2 < EAR_OPEN) closed++;
    if (f.smile >= SMILE_MIN) smiles++;
  }
  return { eyes: { faces, closed, blurry, smiles }, crops, boxes: kept, ms: { find: t1 - t0, mesh: performance.now() - t1 } };
}

/** Variance of the 4-neighbour Laplacian of the face crop, grey, resized to 112x112 first
 * (cv2.Laplacian ksize 1 on a 112-px crop, as in face_labels.blur_var). */
export function sharpness(src: CanvasImageSource, x: number, y: number, w: number, h: number) {
  const c = new OffscreenCanvas(CROP, CROP);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, x, y, w, h, 0, 0, CROP, CROP);
  const { data } = ctx.getImageData(0, 0, CROP, CROP);
  const g = new Float32Array(CROP * CROP);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  let sum = 0, sq = 0, n = 0;
  for (let yy = 1; yy < CROP - 1; yy++) {
    for (let xx = 1; xx < CROP - 1; xx++) {
      const i = yy * CROP + xx;
      const l = g[i - 1] + g[i + 1] + g[i - CROP] + g[i + CROP] - 4 * g[i];
      sum += l;
      sq += l * l;
      n++;
    }
  }
  const mean = sum / n;
  return sq / n - mean * mean;
}

// Face checks in the browser. Since D37 the eyes-open / smiling / covered calls come from our own trained
// face-state CNN (src/keepr/face_state.py, MobileNetV3-Small on a 112-px grey face crop, INT8 weights,
// /models/face_state_int8.onnx + face_state.json). When that file is missing the D20 rules below are used:
// Closed-eye check, same method as the face pseudo-labels (src/keepr/face_labels.py, D20):
// MediaPipe FaceLandmarker, eye aspect ratio (EAR) from the 6-point eye landmarks in pixels, both eyes
// averaged, eyes open when EAR >= 0.204 (fit on CEW closed vs CelebA open faces). Since D45 a face is
// flagged only when the landmarker's eyeBlink blendshape also reads closed (lib/eyerule.ts): fewer false
// flags on smiling faces, no closed eye lost on the hand-labelled set. A blurred face gives a
// low EAR too (the landmarker cannot see the lids), so faces whose 112-px crop has Laplacian variance
// below 116.8 (the D20 "sharp" threshold) are skipped instead of flagged. Smiles: mean of the
// mouthSmileLeft/Right blendshapes >= 0.3378 (fit on CelebA Smiling, D20). The burst pick uses these
// counts before image quality (lib/review.ts, D33).
import type { FaceDetector, FaceLandmarker } from "@mediapipe/tasks-vision";
import { shrink } from "@/lib/images";
import { type Box, createFaceDetector, detectNear, detectTiled } from "@/lib/facedetect";
import { alignFace } from "@/lib/faceid";
import type { InferenceSession } from "onnxruntime-web";
import { createSession, loadOrt } from "@/lib/ort";
import { eyesShut } from "@/lib/eyerule";

export { BLINK_CLOSED, EAR_OPEN, eyesShut } from "@/lib/eyerule";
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
export type Eyes = { faces: number; closed: number; blurry: number; smiles: number; covered?: number };

/** Our face-state model (D37): grey 112-px crop around the mesh box -> P(eyes open, smiling, covered). */
export type FaceState = {
  session: InferenceSession;
  size: number;
  side: number;
  thresholds: Record<string, number>;
  /** heads the app takes from the model; the rest stay on the D20 rules (only heads that beat the rule
   * on the 194 hand-labelled faces are listed, D37) */
  use: string[];
};
const STATE_META = "/models/face_state.json";

export async function createFaceState(): Promise<FaceState | null> {
  try {
    const meta = await fetch(STATE_META).then((r) => (r.ok ? r.json() : null));
    if (!meta) return null;
    const session = await createSession(`/models/${meta.file}`, "wasm");
    const use: string[] = meta.use ?? ["eyes_open", "smile", "covered"];
    if (!use.length) return null;
    return { session, size: meta.size, side: meta.side, thresholds: meta.thresholds, use };
  } catch {
    return null;
  }
}

/** The crop the model was trained on (face_state.crop_face): square on the mesh box centre, side x its
 * longer edge, grey (mean of R, G, B is close enough to OpenCV's weighted grey for a CNN; we use the
 * same 0.299/0.587/0.114 weights anyway), values 0..1. */
export function stateCrop(src: OffscreenCanvas, pts: Pt[], size = 112, sideK = 1.1): Float32Array {
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const side = sideK * Math.max(x1 - x0, y1 - y0);
  const c = new OffscreenCanvas(size, size);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, (x0 + x1) / 2 - side / 2, (y0 + y1) / 2 - side / 2, side, side, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const out = new Float32Array(size * size);
  for (let i = 0; i < out.length; i++) out[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
  return out;
}

/** P(eyes open), P(smiling), P(covered) for each crop, one batched run. */
export async function runFaceState(fs: FaceState, crops: Float32Array[]): Promise<Float32Array[]> {
  if (!crops.length) return [];
  const ort = await loadOrt();
  const n = fs.size * fs.size, x = new Float32Array(crops.length * n);
  crops.forEach((c, i) => x.set(c, i * n));
  const out = await fs.session.run({ [fs.session.inputNames[0]]: new ort.Tensor("float32", x, [crops.length, 1, fs.size, fs.size]) });
  const p = out[fs.session.outputNames[0]].data as Float32Array;
  return crops.map((_, i) => p.slice(i * 3, i * 3 + 3));
}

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
  const state = await createFaceState();
  return { lm, det, state };
}

type Pt = { x: number; y: number };
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

export function ear(pts: Pt[], idx: number[]) {
  const p = idx.map((i) => pts[i]);
  return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * dist(p[0], p[3]) + 1e-6);
}

export type FaceChecker = { lm: FaceLandmarker; det: FaceDetector; state?: FaceState | null };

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

export async function checkEyes(fc: FaceChecker, bmp: ImageBitmap): Promise<Eyes> {
  return (await checkFaces(fc, bmp, shrink(bmp, DETECT_SIDE), false)).eyes;
}

/** Eye/smile/blur counts for every main face, plus (when asked) an aligned ArcFace crop of every sharp
 * face for the person split (lib/faceid.ts). Faces are found with tiled BlazeFace first (D35), because
 * the FaceLandmarker's own detector misses faces that are small in the frame (full-body, group and
 * stage shots); each face is then meshed on its own zoomed-in crop of the full-resolution photo.
 * Blurred faces get no crop: blur pulls same-person similarity down toward the cut-off (0.37 on the
 * blurred demo shots vs 0.96+ sharp), so they would cause false splits. */
export async function checkFaces(
  fc: FaceChecker,
  bmp: ImageBitmap,
  work: OffscreenCanvas,
  wantCrops: boolean,
  hint: Box[] = [],
): Promise<{ eyes: Eyes; crops: Float32Array[]; widths: number[]; boxes: Box[]; ms: { find: number; mesh: number; state: number } }> {
  const t0 = performance.now();
  const k = work.width / bmp.width;
  type Found = { box: Box; c: OffscreenCanvas; pts: Pt[]; orig: Pt[]; smile: number; blink: number | null; cx: number; cy: number; width: number };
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
    const bl = bs.filter((x) => x.categoryName.startsWith("eyeBlink")).map((x) => x.score);
    const blink = bl.length ? bl.reduce((a, v) => a + v, 0) / bl.length : null;
    const toOrig = (p: Pt) => ({ x: bx - side / 2 + (p.x * side) / FACE_CROP, y: by - side / 2 + (p.y * side) / FACE_CROP });
    found.push({ box: scaled(b, 1 / work.width, 1 / work.height), c, pts, orig: pts.map(toOrig), smile: sm.length ? sm.reduce((a, v) => a + v, 0) / sm.length : 0, blink, cx, cy, width });
  }
  const largest = Math.max(0, ...found.map((f) => f.width));
  const crops: Float32Array[] = [];
  const kept: Box[] = [];
  let faces = 0, closed = 0, blurry = 0, smiles = 0, covered = 0;
  const judged: Found[] = [];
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
    judged.push(f);
  }
  const t2 = performance.now();
  if (fc.state) {
    // our trained model (D37); a covered face counts as covered only, its eyes/smile are not judged
    const th = fc.state.thresholds;
    const use = new Set(fc.state.use);
    const ps = await runFaceState(fc.state, judged.map((f) => stateCrop(f.c, f.pts, fc.state!.size, fc.state!.side)));
    for (const [i, [pOpen, pSmile, pCov]] of ps.entries()) {
      const f = judged[i];
      if (use.has("covered") && pCov >= th.covered) {
        covered++;
        continue;
      }
      const shut = use.has("eyes_open") ? pOpen < th.eyes_open : eyesShut((ear(f.pts, LEFT_EYE) + ear(f.pts, RIGHT_EYE)) / 2, f.blink);
      const smiling = use.has("smile") ? pSmile >= th.smile : f.smile >= SMILE_MIN;
      if (shut) closed++;
      if (smiling) smiles++;
    }
  } else {
    for (const f of judged) {
      if (eyesShut((ear(f.pts, LEFT_EYE) + ear(f.pts, RIGHT_EYE)) / 2, f.blink)) closed++;
      if (f.smile >= SMILE_MIN) smiles++;
    }
  }
  if (wantCrops) for (const f of judged) crops.push(alignFace(f.c, f.pts));
  const t3 = performance.now();
  return {
    eyes: { faces, closed, blurry, smiles, covered },
    crops,
    widths: wantCrops ? judged.map((f) => f.width) : [], // face width (px) behind each crop, for the person split (D41)
    boxes: kept,
    ms: { find: t1 - t0, mesh: t2 - t1, state: t3 - t2 },
  };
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

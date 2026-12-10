// Closed-eye check in the browser, same method as the face pseudo-labels (src/keepr/face_labels.py, D20):
// MediaPipe FaceLandmarker, eye aspect ratio (EAR) from the 6-point eye landmarks in pixels, both eyes
// averaged, eyes open when EAR >= 0.204 (fit on CEW closed vs CelebA open faces). A blurred face gives a
// low EAR too (the landmarker cannot see the lids), so faces whose 112-px crop has Laplacian variance
// below 116.8 (the D20 "sharp" threshold) are skipped instead of flagged. Smiles: mean of the
// mouthSmileLeft/Right blendshapes >= 0.3378 (fit on CelebA Smiling, D20). The burst pick uses these
// counts before image quality (lib/review.ts, D33).
import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import { alignFace } from "@/lib/faceid";

export const EAR_OPEN = 0.204;
export const SHARP_MIN = 116.8;
export const SMILE_MIN = 0.3378;
const CROP = 112;
const LEFT_EYE = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE = [362, 385, 387, 263, 373, 380];
const MAX_SIDE = 1280;
/** Faces narrower than this (px, in the 1280-px image) are skipped: their eye landmarks are too coarse. */
const MIN_FACE_PX = 48;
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

export async function createEyeChecker(): Promise<FaceLandmarker> {
  quietMediaPipeLogs();
  const { FaceLandmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
  const local = await fetch(LOCAL_MODEL, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: local ? LOCAL_MODEL : REMOTE_MODEL, delegate: "CPU" },
    runningMode: "IMAGE",
    numFaces: 10,
    outputFaceBlendshapes: true,
    minFaceDetectionConfidence: 0.5,
  });
}

type Pt = { x: number; y: number };
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

export function ear(pts: Pt[], idx: number[]) {
  const p = idx.map((i) => pts[i]);
  return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * dist(p[0], p[3]) + 1e-6);
}

export function checkEyes(lm: FaceLandmarker, bmp: ImageBitmap): Eyes {
  return checkFaces(lm, bmp, false).eyes;
}

/** Eye/smile/blur counts, plus (when asked) an aligned ArcFace crop of every sharp face for the person
 * split (lib/faceid.ts). Blurred faces get no crop: blur pulls same-person similarity down toward the
 * cut-off (0.37 on the blurred demo shots vs 0.96+ sharp), so they would cause false splits. */
export function checkFaces(lm: FaceLandmarker, bmp: ImageBitmap, wantCrops: boolean): { eyes: Eyes; crops: Float32Array[] } {
  const crops: Float32Array[] = [];
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const W = Math.round(bmp.width * k), H = Math.round(bmp.height * k);
  const c = new OffscreenCanvas(W, H);
  c.getContext("2d")!.drawImage(bmp, 0, 0, W, H);
  const res = lm.detect(c as unknown as HTMLCanvasElement);
  let faces = 0, closed = 0, blurry = 0, smiles = 0;
  for (const [i, marks] of res.faceLandmarks.entries()) {
    const pts = marks.map((m) => ({ x: m.x * W, y: m.y * H }));
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const x0 = Math.max(0, Math.min(...xs)), y0 = Math.max(0, Math.min(...ys));
    const w = Math.min(W, Math.max(...xs)) - x0, h = Math.min(H, Math.max(...ys)) - y0;
    if (w < MIN_FACE_PX || h < 1) continue;
    if (sharpness(c, x0, y0, w, h) < SHARP_MIN) {
      blurry++;
      continue;
    }
    faces++;
    if (wantCrops) crops.push(alignFace(c, pts));
    if ((ear(pts, LEFT_EYE) + ear(pts, RIGHT_EYE)) / 2 < EAR_OPEN) closed++;
    const bs = res.faceBlendshapes?.[i]?.categories ?? [];
    const smile = bs.filter((c) => c.categoryName.startsWith("mouthSmile")).map((c) => c.score);
    if (smile.length && smile.reduce((a, b) => a + b, 0) / smile.length >= SMILE_MIN) smiles++;
  }
  return { eyes: { faces, closed, blurry, smiles }, crops };
}

/** Variance of the 4-neighbour Laplacian of the face crop, grey, resized to 112x112 first
 * (cv2.Laplacian ksize 1 on a 112-px crop, as in face_labels.blur_var). */
export function sharpness(src: OffscreenCanvas, x: number, y: number, w: number, h: number) {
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

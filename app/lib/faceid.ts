// Who is in a photo, for splitting bursts by person (decisions.md D34). Each face found by the
// FaceLandmarker is aligned to the standard ArcFace 112x112 crop from 5 landmarks (eye centres, nose
// tip, mouth corners) and embedded with InsightFace MobileFaceNet (w600k_mbf, INT8 weights, 3.5 MB,
// fetched by app/scripts/get_face_model.py). Embeddings stay in memory and are never saved or sent.
import type { InferenceSession } from "onnxruntime-web";
import { createSession, run } from "@/lib/ort";

export const FACE_MODEL = "/models/face_embed.onnx";
const SIZE = 112;
/** ArcFace reference points in the 112x112 crop: left eye, right eye, nose, left / right mouth corner */
const TEMPLATE = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];
// MediaPipe FaceMesh indices: iris centres, nose tip, mouth corners
const IRIS = [468, 473], NOSE = 1, MOUTH = [61, 291];

type Pt = { x: number; y: number };

/** Null when the model file is missing (run app/scripts/get_face_model.py); the app then groups
 * without the person split. */
export async function createFaceEmbedder(): Promise<InferenceSession | null> {
  const ok = await fetch(FACE_MODEL, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  return ok ? createSession(FACE_MODEL, "wasm").catch(() => null) : null;
}

/** The 5 ArcFace points from the 478 FaceMesh landmarks, ordered left to right in the image. */
export function fivePoints(pts: Pt[]): Pt[] {
  const byX = (a: Pt, b: Pt) => a.x - b.x;
  const eyes = IRIS.map((i) => pts[i]).sort(byX);
  const mouth = MOUTH.map((i) => pts[i]).sort(byX);
  return [eyes[0], eyes[1], pts[NOSE], mouth[0], mouth[1]];
}

/** Least-squares similarity transform (scale, rotation, shift) taking src points onto dst:
 * x' = a x - b y + tx, y' = b x + a y + ty. */
export function similarityTransform(src: Pt[], dst: number[][]) {
  const n = src.length;
  const mx = src.reduce((s, p) => s + p.x, 0) / n, my = src.reduce((s, p) => s + p.y, 0) / n;
  const ux = dst.reduce((s, p) => s + p[0], 0) / n, uy = dst.reduce((s, p) => s + p[1], 0) / n;
  let num_a = 0, num_b = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i].x - mx, y = src[i].y - my, X = dst[i][0] - ux, Y = dst[i][1] - uy;
    num_a += x * X + y * Y;
    num_b += x * Y - y * X;
    den += x * x + y * y;
  }
  const a = num_a / (den || 1), b = num_b / (den || 1);
  return { a, b, tx: ux - (a * mx - b * my), ty: uy - (b * mx + a * my) };
}

/** Aligned 112x112 RGB crop as a CHW tensor scaled to [-1, 1], as InsightFace expects. */
export function alignFace(src: OffscreenCanvas, pts: Pt[]): Float32Array {
  const { a, b, tx, ty } = similarityTransform(fivePoints(pts), TEMPLATE);
  const c = new OffscreenCanvas(SIZE, SIZE);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.setTransform(a, b, -b, a, tx, ty);
  ctx.drawImage(src, 0, 0);
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  const n = SIZE * SIZE, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) out[ch * n + i] = (data[i * 4 + ch] - 127.5) / 127.5;
  return out;
}

/** L2-normalised 512-d identity embedding of one aligned crop. */
export async function embedFace(session: InferenceSession, crop: Float32Array): Promise<Float32Array> {
  const v = Float32Array.from(await run(session, crop, SIZE));
  let s = 0;
  for (const x of v) s += x * x;
  const k = 1 / (Math.sqrt(s) || 1);
  return v.map((x) => x * k);
}

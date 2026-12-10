// Finding every face, small ones included (D10, reused by the main page in D35). BlazeFace sees the
// photo squashed to 128x128 px, so a face that is 5% of a group or full-body shot ends up a few pixels
// wide and is missed. We also run it on overlapping zoomed-in tiles (a half, a quarter and a sixth
// of the short side), map the boxes back, and merge duplicates.
import type { FaceDetector } from "@mediapipe/tasks-vision";

export const DETECTOR_LOCAL = "/models/blaze_face_short_range.tflite";
export const DETECTOR_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";

export type Box = { x: number; y: number; w: number; h: number; score: number };
type Source = CanvasImageSource & { width: number; height: number };

const TILE_FRACTIONS = [1 / 2, 1 / 4, 1 / 6];
const TILE_OVERLAP = 0.25;
// A zoomed-in tile of plain texture (curtain, wall, shirt) can fool BlazeFace at 50-66%, so tile
// hits need a higher score than whole-photo hits. Real faces in tiles usually score above this.
const TILE_MIN_SCORE = 0.8;

export async function createFaceDetector(): Promise<FaceDetector> {
  const { FaceDetector, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const fileset = await FilesetResolver.forVisionTasks("/mediapipe");
  const local = await fetch(DETECTOR_LOCAL, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  return FaceDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: local ? DETECTOR_LOCAL : DETECTOR_REMOTE },
    runningMode: "IMAGE",
    minDetectionConfidence: 0.5,
  });
}

export function overlap(a: Box, b: Box) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  // intersection over the smaller box, so a face cut by a tile edge merges with the whole face
  return (ix * iy) / Math.max(1, Math.min(a.w * a.h, b.w * b.h));
}

export function mergeBoxes(boxes: Box[]) {
  const kept: Box[] = [];
  for (const b of [...boxes].sort((p, q) => q.score - p.score)) {
    if (kept.every((k) => overlap(k, b) < 0.5)) kept.push(b);
  }
  return kept;
}

export function tiles(w: number, h: number, fractions = TILE_FRACTIONS) {
  const out: { x: number; y: number; s: number }[] = [];
  for (const f of fractions) {
    const s = Math.round(Math.min(w, h) * f);
    const step = Math.round(s * (1 - TILE_OVERLAP));
    const xs = [];
    for (let x = 0; x + s < w; x += step) xs.push(x);
    xs.push(w - s);
    const ys = [];
    for (let y = 0; y + s < h; y += step) ys.push(y);
    ys.push(h - s);
    for (const y of ys) for (const x of xs) out.push({ x, y, s });
  }
  return out;
}

/** BlazeFace's input size: tiles are drawn at this size, so a tile costs the same whatever the photo size. */
const TILE_PX = 128;

/** Face boxes in the source's pixel coordinates: whole image plus zoomed tiles, duplicates merged.
 * With stopAtFirstHit, zooming stops at the first level (whole, 1/2, 1/4, 1/6) that finds a face:
 * the main faces of a photo are about the same size, so smaller levels would mostly find bystanders
 * (D36: this cut face finding from ~115 BlazeFace calls to 1-10 on photos with faces). */
export function detectTiled(det: FaceDetector, img: Source, { stopAtFirstHit = false } = {}): Box[] {
  const boxes: Box[] = [];
  const collect = (src: Source, ox: number, oy: number, k: number, minScore = 0) => {
    for (const d of det.detect(src as unknown as HTMLCanvasElement).detections) {
      const b = d.boundingBox;
      if (!b || (d.categories[0]?.score ?? 0) < minScore) continue;
      boxes.push({ x: ox + b.originX * k, y: oy + b.originY * k, w: b.width * k, h: b.height * k, score: d.categories[0]?.score ?? 0 });
    }
  };
  collect(img, 0, 0, 1);
  const c = new OffscreenCanvas(TILE_PX, TILE_PX); // reused: detect() reads it before the next draw
  const ctx = c.getContext("2d")!;
  for (const f of TILE_FRACTIONS) {
    if (stopAtFirstHit && boxes.length) break;
    for (const t of tiles(img.width, img.height, [f])) {
      const side = Math.min(t.s, TILE_PX);
      if (c.width !== side) c.width = c.height = side;
      ctx.drawImage(img, t.x, t.y, t.s, t.s, 0, 0, side, side);
      collect(c, t.x, t.y, t.s / side, TILE_MIN_SCORE);
    }
  }
  return mergeBoxes(boxes);
}

/** Look for faces only around given boxes (each searched in a square 3x its size), e.g. where the faces
 * were in the previous shot of a burst (D36). A few BlazeFace calls instead of up to ~115. */
export function detectNear(det: FaceDetector, img: Source, near: Box[]): Box[] {
  const boxes: Box[] = [];
  const c = new OffscreenCanvas(TILE_PX, TILE_PX);
  const ctx = c.getContext("2d")!;
  for (const h of near) {
    const s = Math.min(Math.max(h.w, h.h) * 3, Math.min(img.width, img.height));
    const x = Math.min(Math.max(0, h.x + h.w / 2 - s / 2), img.width - s);
    const y = Math.min(Math.max(0, h.y + h.h / 2 - s / 2), img.height - s);
    const side = Math.min(s, TILE_PX);
    if (c.width !== side) c.width = c.height = side;
    ctx.clearRect(0, 0, side, side);
    ctx.drawImage(img, x, y, s, s, 0, 0, side, side);
    for (const d of det.detect(c as unknown as HTMLCanvasElement).detections) {
      const b = d.boundingBox;
      if (!b) continue;
      const k = s / side;
      boxes.push({ x: x + b.originX * k, y: y + b.originY * k, w: b.width * k, h: b.height * k, score: d.categories[0]?.score ?? 0 });
    }
  }
  return mergeBoxes(boxes);
}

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

export function tiles(w: number, h: number) {
  const out: { x: number; y: number; s: number }[] = [];
  for (const f of TILE_FRACTIONS) {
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

/** Face boxes in the source's pixel coordinates: whole image plus zoomed tiles, duplicates merged. */
export function detectTiled(det: FaceDetector, img: Source): Box[] {
  const boxes: Box[] = [];
  const collect = (src: Source, ox: number, oy: number, k: number, minScore = 0) => {
    for (const d of det.detect(src as unknown as HTMLCanvasElement).detections) {
      const b = d.boundingBox;
      if (!b || (d.categories[0]?.score ?? 0) < minScore) continue;
      boxes.push({ x: ox + b.originX * k, y: oy + b.originY * k, w: b.width * k, h: b.height * k, score: d.categories[0]?.score ?? 0 });
    }
  };
  collect(img, 0, 0, 1);
  const TILE_PX = 512; // tiles are drawn at most this big; BlazeFace works at 128 px anyway
  for (const t of tiles(img.width, img.height)) {
    const side = Math.min(t.s, TILE_PX);
    const c = new OffscreenCanvas(side, side);
    c.getContext("2d")!.drawImage(img, t.x, t.y, t.s, t.s, 0, 0, side, side);
    collect(c, t.x, t.y, t.s / side, TILE_MIN_SCORE);
  }
  return mergeBoxes(boxes);
}

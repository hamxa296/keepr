// The Keepr pipeline for a batch of photos: decode, make a small thumbnail, score with the shipped
// model (score + embed in one pass), check faces and who is in the photo, and take the 8x8 colour layout
// for grouping. Nothing leaves the device.
import type { InferenceSession } from "onnxruntime-web";
import type { FaceLandmarker } from "@mediapipe/tasks-vision";
import { colourLayout, type Features } from "@/lib/bursts";
import { type Eyes, checkFaces } from "@/lib/eyes";
import { embedFace } from "@/lib/faceid";
import { decode, isImage, toTensorData } from "@/lib/images";
import { type ScorerMeta, SCORER, runScorer } from "@/lib/ort";

export type Photo = Features & {
  id: number;
  file: File;
  name: string;
  thumb: string;
  width: number;
  height: number;
  score: number;
  ms: number;
  /** null when the eye check is off or failed for this photo */
  eyes: Eyes | null;
};

const THUMB = 480;

async function thumbnail(bmp: ImageBitmap) {
  const k = Math.min(1, THUMB / Math.max(bmp.width, bmp.height));
  const c = new OffscreenCanvas(Math.round(bmp.width * k), Math.round(bmp.height * k));
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, 0, 0, c.width, c.height);
  return URL.createObjectURL(await c.convertToBlob({ type: "image/jpeg", quality: 0.85 }));
}

/** Photos sorted by name with numbers in order (IMG_2 before IMG_10), which is capture order for
 * most cameras and phones. Non-images are dropped. */
export function sortPhotos(files: File[]) {
  return files.filter(isImage).sort((a, b) => {
    const pa = a.webkitRelativePath || a.name;
    const pb = b.webkitRelativePath || b.name;
    return pa.localeCompare(pb, undefined, { numeric: true });
  });
}

export async function processPhotos(
  session: InferenceSession,
  meta: ScorerMeta | null,
  files: File[],
  onProgress: (done: number, total: number, photo: Photo | null) => void,
  signal?: { cancelled: boolean },
  eyeChecker?: FaceLandmarker | null,
  faceEmbedder?: InferenceSession | null,
): Promise<{ photos: Photo[]; failed: string[] }> {
  const size = meta?.size ?? 224;
  const resize = meta?.resize ?? SCORER.resize;
  const photos: Photo[] = [];
  const failed: string[] = [];
  for (const [i, file] of files.entries()) {
    if (signal?.cancelled) break;
    let photo: Photo | null = null;
    try {
      const bmp = await decode(file);
      const t0 = performance.now();
      const { score, embed } = await runScorer(session, toTensorData(bmp, size, resize, meta?.mean, meta?.std), size);
      const ms = performance.now() - t0;
      let eyes: Eyes | null = null;
      let people: Float32Array[] | null = null;
      if (eyeChecker) {
        try {
          const r = checkFaces(eyeChecker, bmp, !!faceEmbedder);
          eyes = r.eyes;
          if (faceEmbedder) {
            people = [];
            for (const crop of r.crops) people.push(await embedFace(faceEmbedder, crop));
          }
        } catch {
          eyes = null;
          people = null;
        }
      }
      photo = {
        eyes,
        id: i,
        file,
        name: file.webkitRelativePath || file.name,
        thumb: await thumbnail(bmp),
        width: bmp.width,
        height: bmp.height,
        score,
        embed,
        layout: colourLayout(bmp),
        people,
        ms,
      };
      bmp.close();
      photos.push(photo);
    } catch {
      failed.push(file.name); // e.g. HEIC in a browser that cannot decode it
    }
    onProgress(i + 1, files.length, photo);
  }
  return { photos, failed };
}

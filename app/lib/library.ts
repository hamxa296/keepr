// The Keepr pipeline for a batch of photos: decode, make a small thumbnail, score with the shipped
// model (score + embed in one pass), check faces and who is in the photo, and take the 8x8 colour layout
// for grouping. Nothing leaves the device.
import type { InferenceSession } from "onnxruntime-web";
import { colourLayout, type Features } from "@/lib/bursts";
import { DETECT_SIDE, type Eyes, type FaceChecker, checkFaces, runFaceState } from "@/lib/eyes";
import { readMeta, type PhotoMeta } from "@/lib/events";
import { embedFace } from "@/lib/faceid";
import type { Box } from "@/lib/facedetect";
import { decode, isImage, shrink, toTensorData } from "@/lib/images";
import { type ScorerMeta, SCORER, runScorer } from "@/lib/ort";

export type Photo = Features & {
  id: number;
  file: File;
  name: string;
  thumb: string;
  width: number;
  height: number;
  score: number;
  /** scorer time (preprocessing + model), the number the app reports per photo */
  ms: number;
  /** time per stage, ms: prep = resize to 224, model = scorer inference, find = face finding,
   * mesh = face mesh + eye/smile/blur checks, faceId = face-ID embeddings */
  stages: Stages;
  /** null when the eye check is off or failed for this photo */
  eyes: Eyes | null;
  /** shot time, camera and GPS from EXIF, for event grouping (D41) */
  meta: PhotoMeta;
  /** width in px of the face behind each people[] vector */
  faceWidths: number[] | null;
};

export type Stages = { prep: number; model: number; find: number; mesh: number; faceId: number };

const THUMB = 480;

async function thumbnail(bmp: CanvasImageSource & { width: number; height: number }) {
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
  eyeChecker?: FaceChecker | null,
  faceEmbedder?: InferenceSession | null,
): Promise<{ photos: Photo[]; failed: string[] }> {
  const size = meta?.size ?? 224;
  const resize = meta?.resize ?? SCORER.resize;
  const photos: Photo[] = [];
  const failed: string[] = [];
  let hint: Box[] = []; // where the faces were in the previous photo, as fractions of its size (D36)
  for (const [i, file] of files.entries()) {
    if (signal?.cancelled) break;
    let photo: Photo | null = null;
    try {
      const shot = await readMeta(file); // EXIF header only, ~1 ms
      const bmp = await decode(file);
      const t0 = performance.now();
      // The scorer gets the full photo, exactly as validated at export (D12); shrinking to 1024 px first
      // changed scores by up to 0.15 and saved no time (the shrink itself costs what the resize did).
      const input = toTensorData(bmp, size, resize, meta?.mean, meta?.std);
      const t1 = performance.now();
      const { score, embed } = await runScorer(session, input, size);
      const ms = performance.now() - t0;
      const stages: Stages = { prep: t1 - t0, model: performance.now() - t1, find: 0, mesh: 0, faceId: 0 };
      const t3 = performance.now();
      const work = shrink(bmp, DETECT_SIDE); // for the face finder, the thumbnail and the colour layout
      const shrinkMs = performance.now() - t3;
      let eyes: Eyes | null = null;
      let people: Float32Array[] | null = null;
      let faceWidths: number[] | null = null;
      if (eyeChecker) {
        try {
          const r = await checkFaces(eyeChecker, bmp, work, !!faceEmbedder, hint);
          hint = r.boxes;
          eyes = r.eyes;
          stages.find = shrinkMs + r.ms.find;
          stages.mesh = r.ms.mesh + r.ms.state;
          if (faceEmbedder) {
            const t2 = performance.now();
            faceWidths = r.widths;
            people = [];
            for (const crop of r.crops) people.push(await embedFace(faceEmbedder, crop));
            stages.faceId = performance.now() - t2;
          }
        } catch {
          eyes = null;
          people = null;
          faceWidths = null;
        }
      }
      { const w = window as unknown as { __kp: Record<string, unknown> }; (w.__kp ??= {})[file.name] = { eyes, stages }; }
      { const w = window as unknown as { __kp: Record<string, unknown> }; (w.__kp ??= {})[file.name] = { eyes, stages }; }
      photo = {
        eyes,
        id: i,
        file,
        name: file.webkitRelativePath || file.name,
        thumb: await thumbnail(work),
        width: bmp.width,
        height: bmp.height,
        score,
        embed,
        layout: colourLayout(work),
        people,
        faceWidths,
        meta: shot,
        ms,
        stages,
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

export function median(xs: number[]) {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
}

/** Runs every model once on a blank input so their one-off set-up is not timed as part of a photo (D36). */
export async function warmUp(
  session: InferenceSession,
  size: number,
  eyeChecker?: FaceChecker | null,
  faceEmbedder?: InferenceSession | null,
) {
  await runScorer(session, new Float32Array(3 * size * size), size);
  if (eyeChecker) {
    const c = new OffscreenCanvas(256, 256);
    c.getContext("2d")!.fillRect(0, 0, 256, 256);
    eyeChecker.det.detect(c as unknown as HTMLCanvasElement);
    eyeChecker.lm.detect(c as unknown as HTMLCanvasElement);
    if (eyeChecker.state) await runFaceState(eyeChecker.state, [new Float32Array(eyeChecker.state.size ** 2)]);
  }
  if (faceEmbedder) await embedFace(faceEmbedder, new Float32Array(3 * 112 * 112));
}

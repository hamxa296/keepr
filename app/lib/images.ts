// Image helpers shared by the demo pages. Everything runs in the browser; no photo leaves the device.

export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

export function isImage(file: File) {
  if (file.type.startsWith("image/")) return true;
  if (/\.(jpe?g|png|webp|heic|heif|bmp|gif|avif|dng)$/i.test(file.name)) return true;
  // Android pickers can hand over photos with no MIME type and no extension (content URIs); keep
  // those and let decode() decide, rather than silently dropping the whole selection.
  return file.type === "" && !/\.[a-z0-9]{1,5}$/i.test(file.name) && file.size > 0;
}

/** Decode a photo, honouring its EXIF orientation. */
export async function decode(file: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (e) {
    // Only Safari decodes HEIC/HEIF natively (iPhone default). Elsewhere convert it to JPEG in the
    // browser with libheif (heic2any, loaded only when needed); the photo still never leaves the device.
    const name = (file as File).name ?? "";
    if (!/hei[cf]/i.test(file.type) && !/\.hei[cf]$/i.test(name)) throw e;
    const { default: heic2any } = await import("heic2any");
    const out = await heic2any({ blob: file, toType: "image/jpeg", quality: 0.95 });
    return createImageBitmap(Array.isArray(out) ? out[0] : out, { imageOrientation: "from-image" });
  }
}

/** The photo drawn with its long side at most `maxSide` px. The main page shrinks each photo once to
 * 1024 px for the face finder, the thumbnail and the colour layout (D36). */
export function shrink(img: CanvasImageSource & { width: number; height: number }, maxSide: number) {
  const k = Math.min(1, maxSide / Math.max(img.width, img.height));
  const c = new OffscreenCanvas(Math.round(img.width * k), Math.round(img.height * k));
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c;
}

/**
 * torchvision-style eval transform: resize the short side to `resize`, centre-crop `size`,
 * scale to [0, 1], ImageNet-normalise, NCHW float32.
 */
export function toTensorData(
  img: CanvasImageSource & { width: number; height: number },
  size = 224,
  resize = 256,
  mean: number[] = IMAGENET_MEAN,
  std: number[] = IMAGENET_STD,
) {
  const scale = resize / Math.min(img.width, img.height);
  const w = Math.round(img.width * scale);
  const h = Math.round(img.height * scale);
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);
  const { data } = ctx.getImageData(0, 0, size, size);

  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * plane + i] = (data[i * 4 + c] / 255 - mean[c]) / std[c];
    }
  }
  return out;
}

export function softmax(logits: ArrayLike<number>) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  const exps = Array.from(logits, (v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function topK(probs: number[], k: number) {
  return probs
    .map((p, i) => ({ i, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}

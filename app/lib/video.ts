// Best frame from a video, in the browser. Same steps and settings as scripts/best_frame.py, which is
// what the 24-clip evaluation measured (D38): sample at most 4 fps and about 30 frames per clip, drop
// near-duplicate neighbours (keep the sharpest of each run), drop frames much blurrier than the clip's
// median, score the rest with the Keepr scorer (hflip TTA), show the top 3.

export const VIDEO = {
  maxFps: 4,
  targetFrames: 30,
  /** mean abs difference (0-255) on a 32x32 grey thumbnail below which two frames are the same moment */
  dupThresh: 2.0,
  /** frames sharper than less than this fraction of the clip's median sharpness are dropped */
  blurFrac: 0.35,
  top: 3,
  /** grey image width used for the sharpness measure (the script uses 640 px too) */
  sharpWidth: 640,
};

/** Sample times in seconds: at most `maxFps`, fewer for long clips so about `target` frames come out. */
export function sampleTimes(duration: number, maxFps = VIDEO.maxFps, target = VIDEO.targetFrames): number[] {
  if (!(duration > 0) || !Number.isFinite(duration)) return [0];
  const fps = Math.min(maxFps, target / duration);
  const out: number[] = [];
  for (let k = 0; k / fps < duration - 1e-3; k++) out.push(Math.round((k / fps) * 1000) / 1000);
  return out;
}

/** RGBA pixels to grey (OpenCV's BGR2GRAY weights). */
export function grey(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number): Float32Array {
  const g = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
  return g;
}

/** Variance of the 4-neighbour Laplacian over interior pixels (cv2.Laplacian(..).var(), ksize 1). */
export function laplacianVar(g: Float32Array, w: number, h: number): number {
  let n = 0, sum = 0, sq = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const v = g[i - w] + g[i + w] + g[i - 1] + g[i + 1] - 4 * g[i];
      sum += v;
      sq += v * v;
      n++;
    }
  }
  if (!n) return 0;
  const m = sum / n;
  return sq / n - m * m;
}

export function meanAbsDiff(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

export type Frame = { t: number; sharp: number; small: Float32Array; score: number };

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

/** Indices (into `frames`, in time order) of the candidates: dedup, then the relative blur filter. */
export function selectCandidates<F extends Frame>(frames: F[], opts = VIDEO): number[] {
  const kept: number[] = [];
  let ref: Float32Array | null = null; // thumbnail of the frame that started the current run
  frames.forEach((f, i) => {
    if (ref && meanAbsDiff(f.small, ref) < opts.dupThresh) {
      if (f.sharp > frames[kept[kept.length - 1]].sharp) kept[kept.length - 1] = i; // same moment: keep the sharpest
      return;
    }
    ref = f.small;
    kept.push(i);
  });
  if (!kept.length) return [];
  const med = median(kept.map((i) => frames[i].sharp));
  const sharpEnough = kept.filter((i) => frames[i].sharp >= opts.blurFrac * med);
  if (sharpEnough.length >= Math.min(opts.top, kept.length)) return sharpEnough;
  // never filter below k: take the k sharpest, back in time order
  return [...kept].sort((a, b) => frames[b].sharp - frames[a].sharp).slice(0, opts.top).sort((a, b) => a - b);
}

/** Candidate indices ranked by Keepr score, best first. */
export function rankByScore<F extends Frame>(frames: F[], candidates: number[]) {
  return [...candidates].sort((a, b) => frames[b].score - frames[a].score);
}

/** Mirror an NCHW [1,3,size,size] tensor left-right (for the hflip TTA). */
export function flipTensor(data: Float32Array, size: number) {
  const out = new Float32Array(data.length);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < size; y++) {
      const row = c * size * size + y * size;
      for (let x = 0; x < size; x++) out[row + x] = data[row + size - 1 - x];
    }
  }
  return out;
}

export function isVideo(file: File) {
  return file.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|mkv|3gp)$/i.test(file.name);
}

/** "clip.mp4" at 3.2 s -> "clip_3.20s.jpg" */
export function frameFileName(video: string, t: number) {
  return `${video.replace(/\.[^.]+$/, "")}_${t.toFixed(2)}s.jpg`;
}

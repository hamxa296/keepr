// Burst grouping, all on the device. Two photos are compared by a blend of
//  - the scorer's own pooled features (`embed` output of the ONNX model): what is in the photo, and
//  - an 8x8 colour layout (per-channel standardised): where things are, robust to blur and exposure.
// The scorer was fine-tuned to rank quality, so its features alone split a sharp shot from a blurred
// copy of the same scene; the colour layout holds those together (decisions.md D18).
// Person split (D34): when both photos have faces and the one with fewer faces shows someone who is not
// in the other (face-ID cosine below SAME_PERSON for every face there), the pair is marked as different
// people and can never share a burst, whatever the slider says. Someone turning away or walking in
// does not split a burst; a new or swapped person does.
// Groups come from average-linkage clustering, stopped when the closest pair of groups is below the
// threshold the user sets with the slider.

export const MODEL_WEIGHT = 0.75; // D19: best on real Phototriage val series (was 0.5 in D18)
/** Slider range: low = "same event", high = "near-identical burst". Default from the D19 check on Phototriage val series. */
export const THRESHOLD = { min: 0.3, max: 0.8, step: 0.05, initial: 0.45 };
/** Below this calibrated P(best beats runner-up), say "Not sure" instead of "Best". Provisional:
 * to be replaced by the abstention threshold chosen on val. */
export const NOT_SURE_BELOW = 0.6;

const LAYOUT = 8;

export function colourLayout(img: CanvasImageSource): Float32Array {
  const c = new OffscreenCanvas(LAYOUT, LAYOUT);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, LAYOUT, LAYOUT);
  const { data } = ctx.getImageData(0, 0, LAYOUT, LAYOUT);
  const n = LAYOUT * LAYOUT;
  const out = new Float32Array(3 * n);
  for (let ch = 0; ch < 3; ch++) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += data[i * 4 + ch];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (data[i * 4 + ch] - mean) ** 2;
    const sd = Math.sqrt(v / n) + 1e-6;
    for (let i = 0; i < n; i++) out[i * 3 + ch] = (data[i * 4 + ch] - mean) / sd;
  }
  return normalise(out);
}

export function normalise(v: Float32Array): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const k = 1 / (Math.sqrt(s) || 1);
  return v.map((x) => x * k);
}

export function cosine(a: Float32Array, b: Float32Array) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** ArcFace cosine at or above which two faces count as the same person (D34) */
export const SAME_PERSON = 0.3;
/** Similarity given to a pair of photos of different people: low enough that average linkage never joins them */
export const DIFFERENT_PEOPLE = -1;

/** people: one L2-normalised face-ID embedding per face; null or absent when not checked */
export type Features = { embed: Float32Array | null; layout: Float32Array; people?: Float32Array[] | null };

/** True when both photos have faces and the one with fewer faces has someone the other lacks. */
export function differentPeople(a: Float32Array[] | null | undefined, b: Float32Array[] | null | undefined) {
  if (!a?.length || !b?.length) return false;
  const [few, many] = a.length <= b.length ? [a, b] : [b, a];
  return few.some((f) => Math.max(...many.map((g) => cosine(f, g))) < SAME_PERSON);
}

/** Blended similarity matrix. Falls back to the colour layout alone if the model has no `embed`. */
export function similarity(items: Features[]): number[][] {
  const n = items.length;
  const S = Array.from({ length: n }, () => new Array<number>(n).fill(1));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const a = items[i], b = items[j];
      const lay = cosine(a.layout, b.layout);
      const s = a.embed && b.embed ? MODEL_WEIGHT * cosine(a.embed, b.embed) + (1 - MODEL_WEIGHT) * lay : lay;
      S[i][j] = S[j][i] = differentPeople(a.people, b.people) ? DIFFERENT_PEOPLE : s;
    }
  }
  return S;
}

/** Average-linkage agglomerative clustering. Returns groups of indices, each in input order,
 * groups ordered by their first photo. O(n^3), fine for a few hundred photos. */
export function groupBursts(S: number[][], threshold: number): number[][] {
  let groups = S.map((_, i) => [i]);
  // Running sums of similarity between groups make each merge O(n).
  let sum = S.map((row) => row.slice());
  // Groups holding a pair of different people (D34) are never merged, even if other photos pull them together.
  let block = S.map((row) => row.map((v) => v <= DIFFERENT_PEOPLE));
  while (groups.length > 1) {
    let best = -Infinity, ba = -1, bb = -1;
    for (let a = 0; a < groups.length; a++) {
      for (let b = 0; b < a; b++) {
        if (block[a][b]) continue;
        const avg = sum[a][b] / (groups[a].length * groups[b].length);
        if (avg > best) [best, ba, bb] = [avg, a, b];
      }
    }
    if (best < threshold) break;
    groups[bb] = [...groups[bb], ...groups[ba]].sort((x, y) => x - y);
    for (let k = 0; k < groups.length; k++) {
      sum[bb][k] = sum[k][bb] = sum[bb][k] + sum[ba][k];
      block[bb][k] = block[k][bb] = block[bb][k] || block[ba][k];
    }
    groups = groups.filter((_, k) => k !== ba);
    sum = sum.filter((_, k) => k !== ba).map((row) => row.filter((_, k) => k !== ba));
    block = block.filter((_, k) => k !== ba).map((row) => row.filter((_, k) => k !== ba));
  }
  return groups.sort((x, y) => x[0] - y[0]);
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

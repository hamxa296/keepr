// Turns groups of scored photos into what the user reviews: each burst ranked faces first, then by score; the calibrated
// chance the top photo beats the runner-up, a verdict, and which photos are kept by default.
import { NOT_SURE_BELOW, sigmoid } from "./bursts.ts";

/** eyes: faces = sharp faces checked, closed / smiles of those, blurry = faces too blurred to check;
 * null or absent = not checked */
export type FaceCounts = { faces: number; closed: number; blurry: number; smiles: number; covered?: number };
export type Scored = { id: number; score: number; eyes?: FaceCounts | null };
export type Verdict = "single" | "best" | "not-sure";
/** faces[i] is the face rank of ranked[i] */
export type Burst<P extends Scored> = { ranked: P[]; faces: FaceRank[]; p: number | null; verdict: Verdict };

// Faces come first (D33). Within a burst, photos are ordered by, in turn:
//   1. bad faces: eyes closed, plus faces hidden (covered, turned away or out of frame), counted as how
//      many fewer faces this photo shows than the burst's best shot;
//   2. blurred faces; 3. more smiles; 4. the model's image-quality score.
// A photo with no face check counts as having no face problems (we can't penalise what we didn't see).
//   (D37: "hidden" also counts faces our face-state model sees as covered: hand, mask, sunglasses, object.)
export type FaceRank = { bad: number; closed: number; hidden: number; blurry: number; smiles: number };

export function faceRanks(photos: Scored[]): FaceRank[] {
  const seen = (p: Scored) => (p.eyes ? p.eyes.faces + p.eyes.blurry : 0);
  const most = Math.max(0, ...photos.filter((p) => p.eyes).map(seen));
  return photos.map((p) => {
    if (!p.eyes) return { bad: 0, closed: 0, hidden: 0, blurry: 0, smiles: 0 };
    const hidden = most - seen(p) + (p.eyes.covered ?? 0);
    return { bad: p.eyes.closed + hidden, closed: p.eyes.closed, hidden, blurry: p.eyes.blurry, smiles: p.eyes.smiles };
  });
}

/** < 0 when face rank a beats b, 0 when the faces are equally good */
export function faceOrder(a: FaceRank, b: FaceRank) {
  return a.bad - b.bad || a.blurry - b.blurry || b.smiles - a.smiles;
}

export function reviewBurst<P extends Scored>(photos: P[], temperature = 1): Burst<P> {
  const fr0 = faceRanks(photos);
  const fr = new Map(photos.map((p, i) => [p, fr0[i]]));
  const ranked = [...photos].sort((a, b) => faceOrder(fr.get(a)!, fr.get(b)!) || b.score - a.score || a.id - b.id);
  const faces = ranked.map((p) => fr.get(p)!);
  if (ranked.length < 2) return { ranked, faces, p: null, verdict: "single" };
  // The top photo won on faces: a clear pick, whatever the quality gap. Otherwise use the calibrated chance.
  if (faceOrder(faces[0], faces[1]) < 0) return { ranked, faces, p: null, verdict: "best" };
  const p = sigmoid((ranked[0].score - ranked[1].score) / temperature);
  return { ranked, faces, p, verdict: p >= NOT_SURE_BELOW ? "best" : "not-sure" };
}

/** Default keep set: the Best of each burst; both of the top two when it is Not sure (the user
 * decides); single photos are kept. */
export function defaultKeeps<P extends Scored>(bursts: Burst<P>[]): Set<number> {
  const keep = new Set<number>();
  for (const b of bursts) {
    keep.add(b.ranked[0].id);
    if (b.verdict === "not-sure") keep.add(b.ranked[1].id);
  }
  return keep;
}

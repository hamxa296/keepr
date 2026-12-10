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

// ---------------------------------------------------------------------------------------------
// Photographer controls and presets (decisions.md D42). They only change which photos are kept by
// default; the ranking inside a burst is unchanged. The user's own taps (keep / skip / rescue) are
// applied on top and survive any change of control or preset.

export type Controls = {
  /** always keep the top N of every burst */
  keepTop: number;
  /** also keep a runner-up whose calibrated chance of beating the pick is above this (and whose faces
   * are as good). 0.4 = the old "Not sure" rule (P(best) < 0.6); higher = stricter, 0.5 = never. */
  closeCall: number;
  /** never drop a shot where faces were checked and every face is visible with eyes open */
  protectOpen: boolean;
};

export const DEFAULT_CONTROLS: Controls = { keepTop: 1, closeCall: 1 - NOT_SURE_BELOW, protectOpen: false };
export const CLOSE_CALL = { strict: 0.5, relaxed: 0.1, step: 0.05 };

/** True when faces were checked, there is at least one, and none is closed, hidden or covered. */
export function eyesOpenShot(f: FaceRank, p: Scored) {
  return !!p.eyes && p.eyes.faces > 0 && f.bad === 0;
}

/** Default keep set under the controls. With DEFAULT_CONTROLS this equals defaultKeeps(). */
export function keepsFor<P extends Scored>(bursts: Burst<P>[], c: Controls, temperature = 1): Set<number> {
  const keep = new Set<number>();
  for (const b of bursts) {
    const top = b.ranked[0];
    b.ranked.forEach((p, i) => {
      if (i < Math.max(1, c.keepTop)) return void keep.add(p.id);
      const tiedOnFaces = faceOrder(b.faces[0], b.faces[i]) === 0;
      const chance = 1 - sigmoid((top.score - p.score) / temperature); // P(this one beats the pick)
      if (tiedOnFaces && chance > c.closeCall) keep.add(p.id);
      if (c.protectOpen && eyesOpenShot(b.faces[i], p)) keep.add(p.id);
    });
  }
  return keep;
}

/** The user's own choices on top of the defaults: true = keep (or rescued), false = skip. */
export function applyOverrides(defaults: Set<number>, overrides: Map<number, boolean>): Set<number> {
  const keep = new Set(defaults);
  for (const [id, k] of overrides) if (k) keep.add(id);
  else keep.delete(id);
  return keep;
}

export type PresetName = "casual" | "wedding" | "sports" | "conference";
export type Preset = {
  label: string;
  hint: string;
  level: "event" | "scene" | "person" | "burst";
  /** burst similarity threshold (the old slider) */
  threshold: number;
  controls: Controls;
};

/** One-click settings (D42). Casual = the app's previous behaviour. */
export const PRESETS: Record<PresetName, Preset> = {
  casual: {
    label: "Casual",
    hint: "Camera roll: one keeper per burst, both top shots when it's a toss-up.",
    level: "burst",
    threshold: 0.45,
    controls: { ...DEFAULT_CONTROLS },
  },
  wedding: {
    label: "Wedding",
    hint: "People matter most: keep close calls and never drop a shot where everyone's eyes are open.",
    level: "burst",
    threshold: 0.5,
    controls: { keepTop: 1, closeCall: 0.3, protectOpen: true },
  },
  sports: {
    label: "Sports",
    hint: "Fast action: looser bursts, keep the top 2 frames, strict on close calls.",
    level: "burst",
    threshold: 0.4,
    controls: { keepTop: 2, closeCall: 0.45, protectOpen: false },
  },
  conference: {
    label: "Conference",
    hint: "Talks and prize-givings: one keeper per speaker or recipient.",
    level: "person",
    threshold: 0.45,
    controls: { keepTop: 1, closeCall: 0.4, protectOpen: false },
  },
};

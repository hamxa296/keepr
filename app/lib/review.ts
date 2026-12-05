// Turns groups of scored photos into what the user reviews: each burst ranked by score, the calibrated
// chance the top photo beats the runner-up, a verdict, and which photos are kept by default.
import { NOT_SURE_BELOW, sigmoid } from "./bursts.ts";

export type Scored = { id: number; score: number };
export type Verdict = "single" | "best" | "not-sure";
export type Burst<P extends Scored> = { ranked: P[]; p: number | null; verdict: Verdict };

export function reviewBurst<P extends Scored>(photos: P[], temperature = 1): Burst<P> {
  const ranked = [...photos].sort((a, b) => b.score - a.score || a.id - b.id);
  if (ranked.length < 2) return { ranked, p: null, verdict: "single" };
  const p = sigmoid((ranked[0].score - ranked[1].score) / temperature);
  return { ranked, p, verdict: p >= NOT_SURE_BELOW ? "best" : "not-sure" };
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

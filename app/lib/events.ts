// Grouping a whole folder into Event > Scene > Person > Burst (decisions.md D41, design D24 in
// docs/planning/event_grouping_design.md). Everything runs on the device, on what the app already has per
// photo: the scorer's `embed`, the 8x8 colour layout, the face-ID vectors of the faces (D34), and the
// camera's own shot time from EXIF.
//
//   time    DateTimeOriginal (+ sub-seconds), never the file's modified date. A rule-based trust check
//           decides whether the clock can be used at all (stripped, transfer-stamped, reset or shuffled
//           clocks fail it). If it fails, every level below runs on content only.
//   EVENT   the time-sorted list is cut at gaps that are unusually long for this folder, or GPS jumps > 1 km.
//   SCENE   average-linkage clustering inside an event, where only neighbours in time may merge and a time
//           gap lowers similarity; with untrusted time, plain average linkage on content.
//   PERSON  inside a scene, people seen in most photos are "constant" (the dean, the session chair); a new
//           sub-group starts when the main "varying" person changes (the next prize winner or speaker).
//   BURST   today's burst clustering (lib/bursts.ts) inside a person group, with the slider threshold, and
//           never across more than BURST_GAP_S seconds of trusted time.
import { MODEL_WEIGHT, SAME_PERSON, DIFFERENT_PEOPLE, cosine, groupBursts, similarity, type Features } from "./bursts.ts";

export type Level = "event" | "scene" | "person" | "burst";
export const LEVELS: Level[] = ["event", "scene", "person", "burst"];

export type Gps = { lat: number; lon: number };
/** time: seconds (camera's local clock read as UTC; only differences matter); camera: Make + Model */
export type PhotoMeta = { time: number | null; camera: string; gps: Gps | null };

/** One photo as the grouping sees it. faceWidths[i] is the width in pixels of the face behind people[i]. */
export type GroupItem = Features & { meta?: PhotoMeta | null; faceWidths?: number[] | null };

// ---- tuning (starting values from the design; see D41 for why each was picked) ----
/** Trust check: share of photos that must carry a shot time */
export const MIN_COVERAGE = 0.7;
/** Trust check: share of photos on one identical timestamp above which the clock looks transfer-stamped */
export const MAX_SAME_STAMP = 0.5;
/** Trust check: time-neighbours must look this much more alike than random pairs (median cosine) */
export const MIN_PIXEL_AGREEMENT = 0.05;
/** Event: never cut on a gap shorter than this, whatever the folder's rhythm */
export const MIN_EVENT_GAP_S = 15 * 60;
/** Event: a GPS jump longer than this starts a new event */
export const GPS_JUMP_KM = 1;
/** Scene: merge threshold on blended similarity (= the old slider's loosest "same event" setting) */
export const SCENE_THRESHOLD = 0.3;
/** Scene: similarity lost per unit of time gap, saturating at TIME_TAU_S */
export const TIME_LAMBDA = 0.3;
export const TIME_TAU_S = 10 * 60;
/** Person: someone seen in at least this share of a scene's photos with faces is constant, not a subject */
export const CONSTANT_SHARE = 0.6;
/** Person: the subject's face must be at least this share of the largest face in the photo */
export const SUBJECT_MIN_SHARE = 0.6;
/** Burst: shots more than this far apart (trusted, real times) are never one burst */
export const BURST_GAP_S = 30;
/** Clustering without the time constraint is O(n^3): cluster blocks of this size first, then merge */
const BLOCK = 300;

// ---------------------------------------------------------------------------------------------
// EXIF time

/** "2026:12:10 14:03:22" (+ sub-seconds "45" = .45 s) -> seconds, or null when missing or malformed. */
export function parseExifTime(dt: unknown, subsec?: unknown): number | null {
  if (typeof dt !== "string") return null;
  const m = dt.trim().match(/^(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})/);
  if (!m) return null;
  const [y, mo, d, h, mi, s] = m.slice(1).map(Number);
  if (!y || mo < 1 || mo > 12 || d < 1 || d > 31) return null;
  let t = Date.UTC(y, mo - 1, d, h, mi, s) / 1000;
  const ss = String(subsec ?? "").trim();
  if (/^\d+$/.test(ss)) t += Number(`0.${ss}`);
  return t;
}

function dms(v: unknown, ref: unknown): number | null {
  const a = Array.isArray(v) ? v.map(Number) : typeof v === "number" ? [v] : null;
  if (!a || a.some((x) => !Number.isFinite(x))) return null;
  const deg = (a[0] ?? 0) + (a[1] ?? 0) / 60 + (a[2] ?? 0) / 3600;
  return /^[SW]/i.test(String(ref ?? "")) ? -deg : deg;
}

/** Turns raw EXIF tags (exifr output with reviveValues off) into what the grouping needs. */
export function metaFromTags(tags: Record<string, unknown> | null | undefined): PhotoMeta {
  if (!tags) return { time: null, camera: "", gps: null };
  const time =
    parseExifTime(tags.DateTimeOriginal, tags.SubSecTimeOriginal) ?? parseExifTime(tags.CreateDate, tags.SubSecTimeDigitized);
  const camera = [tags.Make, tags.Model].filter((x) => typeof x === "string" && x.trim()).join(" ").trim();
  const lat = dms(tags.GPSLatitude, tags.GPSLatitudeRef), lon = dms(tags.GPSLongitude, tags.GPSLongitudeRef);
  const gps = lat !== null && lon !== null && !(lat === 0 && lon === 0) ? { lat, lon } : null;
  return { time, camera, gps };
}

/** Reads only the file header (a few KB). Never throws: a file without EXIF gives an empty meta. */
export async function readMeta(file: Blob): Promise<PhotoMeta> {
  try {
    const exifr = await import("exifr/dist/lite.esm.mjs");
    // the header only: EXIF sits in the first few KB of a JPEG/HEIC; 512 KB covers big maker notes
    const head = new Uint8Array(await file.slice(0, 512 * 1024).arrayBuffer());
    // (exifr's `pick` option breaks the lite build, so read the small default blocks and take what we need)
    const tags = await exifr.parse(head, { gps: true, ifd1: false, interop: false, reviveValues: false, translateValues: false });
    return metaFromTags(tags);
  } catch {
    return { time: null, camera: "", gps: null };
  }
}

export function km(a: Gps, b: Gps) {
  const r = Math.PI / 180;
  const dLat = (b.lat - a.lat) * r, dLon = (b.lon - a.lon) * r;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(h)));
}

// ---------------------------------------------------------------------------------------------
// Trust check

export type TimeTrust = {
  trusted: boolean;
  /** why the clock is not used (shown in the app), or "" */
  reason: string;
  /** per photo: the time used for grouping (null = no usable time) */
  times: (number | null)[];
};

const median = (xs: number[]) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

/** Blended photo similarity, the same as lib/bursts.ts (D19) but without the person split. */
export function look(a: Features, b: Features) {
  const lay = cosine(a.layout, b.layout);
  return a.embed && b.embed ? MODEL_WEIGHT * cosine(a.embed, b.embed) + (1 - MODEL_WEIGHT) * lay : lay;
}

function sameStampShare(ts: number[]) {
  const count = new Map<number, number>();
  for (const t of ts) count.set(t, (count.get(t) ?? 0) + 1);
  return Math.max(0, ...count.values()) / Math.max(1, ts.length);
}

const plausible = (t: number, now: number) => t >= Date.UTC(2000, 0, 1) / 1000 && t <= now + 86400 * 2;

/**
 * Decides whether shot times can be used. Each camera's clock is checked on its own (a phone with a
 * reset clock does not spoil the DSLR's); then the folder as a whole. now: seconds (for the "not in the
 * future" rule; local clock read as UTC, so allow two days of slack).
 */
export function checkTimes(items: GroupItem[], nowS?: number): TimeTrust {
  const n = items.length;
  const times: (number | null)[] = items.map((it) => it.meta?.time ?? null);
  const none = (reason: string): TimeTrust => ({ trusted: false, reason, times: times.map(() => null) });
  if (!n) return none("");
  const now = nowS ?? Date.now() / 1000 + 14 * 3600; // (read only when there are photos: never while prerendering)
  // per camera: implausible dates and transfer stamps
  const byCam = new Map<string, number[]>();
  items.forEach((it, i) => {
    if (times[i] === null) return;
    const c = it.meta?.camera ?? "";
    byCam.set(c, [...(byCam.get(c) ?? []), i]);
  });
  for (const idx of byCam.values()) {
    const ts = idx.map((i) => times[i]!);
    const bad = ts.filter((t) => !plausible(t, now)).length > ts.length / 2 || (ts.length >= 4 && sameStampShare(ts) > MAX_SAME_STAMP);
    if (bad) for (const i of idx) times[i] = null;
    else for (const i of idx) if (!plausible(times[i]!, now)) times[i] = null;
  }
  const have = times.filter((t) => t !== null) as number[];
  const raw = items.filter((it) => it.meta?.time != null).length;
  if (raw < MIN_COVERAGE * n) return none("Most photos carry no shot time (messaging apps strip it), so grouping uses content only.");
  if (have.length < MIN_COVERAGE * n)
    return none("Shot times look wrong (one time stamped on every file, or a reset camera clock), so grouping uses content only.");
  if (have.length >= 4 && sameStampShare(have) > MAX_SAME_STAMP)
    return none("Shot times look wrong (one time stamped on every file), so grouping uses content only.");
  // agrees with the pixels: photos next to each other in time should look more alike than random pairs
  const idx = times.map((t, i) => [t, i] as const).filter(([t]) => t !== null).sort((a, b) => a[0]! - b[0]! || a[1] - b[1]).map(([, i]) => i);
  if (idx.length >= 8) {
    const near: number[] = [], rand: number[] = [];
    for (let k = 1; k < idx.length; k++) near.push(look(items[idx[k - 1]], items[idx[k]]));
    // fixed pseudo-random pairs, so the result does not change between runs
    let s = 12345;
    for (let k = 0; k < Math.min(400, idx.length * 4); k++) {
      s = (s * 1103515245 + 12345) % 2147483648;
      const a = s % idx.length;
      s = (s * 1103515245 + 12345) % 2147483648;
      const b = s % idx.length;
      if (a !== b) rand.push(look(items[idx[a]], items[idx[b]]));
    }
    if (median(near) - median(rand) < MIN_PIXEL_AGREEMENT)
      return none("Shot times don't match the photos (photos next to each other in time look unrelated), so grouping uses content only.");
  }
  return { trusted: true, reason: "", times: alignCameras(items, times) };
}

/**
 * Second cameras often run minutes or an hour off the main one. For each other camera, every sampled
 * photo votes for the offset to the main-camera photo it looks most like; the median vote is applied
 * if it makes that camera's photos look more like their new time-neighbours (D41).
 */
export function alignCameras(items: GroupItem[], times: (number | null)[]): (number | null)[] {
  const byCam = new Map<string, number[]>();
  times.forEach((t, i) => t !== null && byCam.set(items[i].meta?.camera ?? "", [...(byCam.get(items[i].meta?.camera ?? "") ?? []), i]));
  if (byCam.size < 2) return times;
  const cams = [...byCam.entries()].sort((a, b) => b[1].length - a[1].length);
  const main = cams[0][1].slice().sort((a, b) => times[a]! - times[b]!);
  const out = times.slice();
  const nearestLook = (i: number, t: number) => {
    let lo = 0, hi = main.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (times[main[mid]]! < t) lo = mid + 1;
      else hi = mid;
    }
    const js = [main[lo], main[Math.max(0, lo - 1)]];
    return Math.max(...js.map((j) => look(items[i], items[j])));
  };
  for (const [, idx] of cams.slice(1)) {
    const sample = idx.filter((_, k) => k % Math.max(1, Math.ceil(idx.length / 60)) === 0);
    const votes: { off: number; s: number }[] = [];
    for (const i of sample) {
      let best = -Infinity, bj = -1;
      for (const j of main) {
        const v = look(items[i], items[j]);
        if (v > best) [best, bj] = [v, j];
      }
      votes.push({ off: times[bj]! - times[i]!, s: best });
    }
    // the more confident half of the votes
    const good = votes.sort((a, b) => b.s - a.s).slice(0, Math.max(1, Math.ceil(votes.length / 2)));
    const off = median(good.map((v) => v.off));
    if (Math.abs(off) < 60) continue;
    const before = median(sample.map((i) => nearestLook(i, times[i]!)));
    const after = median(sample.map((i) => nearestLook(i, times[i]! + off)));
    if (after - before >= MIN_PIXEL_AGREEMENT) for (const i of idx) out[i] = times[i]! + off;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Level 1: events

/** Groups of positions in `order` (time-sorted), cut at long gaps for this folder and at GPS jumps. */
export function splitEvents(order: number[], times: number[], gps: (Gps | null)[] = []): number[][] {
  if (!order.length) return [];
  const gaps = order.slice(1).map((i, k) => Math.max(0, times[i] - times[order[k]]));
  const lg = gaps.map((g) => Math.log1p(g));
  const W = 10;
  const out: number[][] = [[order[0]]];
  let lastGps: Gps | null = gps[order[0]] ?? null;
  for (let k = 0; k < gaps.length; k++) {
    // adaptive cut: longer than usual for the surrounding stretch of the folder (PhotoTOC-style)
    // (the gap itself is left out, so one huge gap cannot raise its own bar)
    const win = lg.filter((_, j) => j !== k && Math.abs(j - k) <= W);
    const m = win.reduce((a, b) => a + b, 0) / Math.max(1, win.length);
    const sd = Math.sqrt(win.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, win.length));
    const cut = Math.max(MIN_EVENT_GAP_S, Math.expm1(m + 2 * sd));
    const i = order[k + 1];
    const g = gps[i] ?? null;
    const jump = !!(g && lastGps && km(g, lastGps) > GPS_JUMP_KM);
    if (g) lastGps = g;
    if (gaps[k] > cut || jump) out.push([i]);
    else out[out.length - 1].push(i);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Level 2: scenes

type Cluster = { members: number[]; e: Float64Array | null; l: Float64Array; t0: number; t1: number };

/**
 * Average-linkage clustering by centroids: the mean of unit vectors dotted with another mean is exactly
 * the average pairwise cosine, so this is the same average linkage as lib/bursts.ts at O(d) per pair.
 * adjacentOnly: only neighbouring clusters (in the given order) may merge, and time gaps cost similarity.
 */
export function clusterScenes(
  items: GroupItem[],
  start: number[][],
  threshold: number,
  opts: { adjacentOnly: boolean; times?: (number | null)[] },
): number[][] {
  const useEmbed = start.every((g) => g.every((i) => items[i].embed));
  const make = (members: number[]): Cluster => {
    const d = items[members[0]].layout.length;
    const l = new Float64Array(d);
    const de = useEmbed ? items[members[0]].embed!.length : 0;
    const e = useEmbed ? new Float64Array(de) : null;
    let t0 = Infinity, t1 = -Infinity;
    for (const i of members) {
      const it = items[i];
      for (let k = 0; k < d; k++) l[k] += it.layout[k];
      if (e) for (let k = 0; k < de; k++) e[k] += it.embed![k];
      const t = opts.times?.[i];
      if (t != null) [t0, t1] = [Math.min(t0, t), Math.max(t1, t)];
    }
    for (let k = 0; k < d; k++) l[k] /= members.length;
    if (e) for (let k = 0; k < e.length; k++) e[k] /= members.length;
    return { members, e, l, t0, t1 };
  };
  const dot = (a: Float64Array, b: Float64Array) => {
    let s = 0;
    for (let k = 0; k < a.length; k++) s += a[k] * b[k];
    return s;
  };
  const sim = (a: Cluster, b: Cluster) => {
    let s = a.e && b.e ? MODEL_WEIGHT * dot(a.e, b.e) + (1 - MODEL_WEIGHT) * dot(a.l, b.l) : dot(a.l, b.l);
    if (opts.adjacentOnly && Number.isFinite(a.t0) && Number.isFinite(b.t0)) {
      const gap = Math.max(0, Math.max(a.t0, b.t0) - Math.min(a.t1, b.t1));
      s -= TIME_LAMBDA * Math.min(1, gap / TIME_TAU_S);
    }
    return s;
  };
  const cl = start.map(make);
  if (opts.adjacentOnly) {
    // neighbours only: n-1 candidate pairs, recompute the two around each merge
    const s = cl.slice(1).map((c, k) => sim(cl[k], c));
    while (cl.length > 1) {
      let best = -Infinity, k = -1;
      for (let j = 0; j < s.length; j++) if (s[j] > best) [best, k] = [s[j], j];
      if (best < threshold) break;
      cl[k] = make([...cl[k].members, ...cl[k + 1].members]);
      cl.splice(k + 1, 1);
      s.splice(k, 1);
      if (k > 0) s[k - 1] = sim(cl[k - 1], cl[k]);
      if (k < cl.length - 1) s[k] = sim(cl[k], cl[k + 1]);
    }
  } else {
    const S = cl.map((a) => cl.map((b) => sim(a, b)));
    while (cl.length > 1) {
      let best = -Infinity, ba = -1, bb = -1;
      for (let a = 0; a < cl.length; a++) for (let b = 0; b < a; b++) if (S[a][b] > best) [best, ba, bb] = [S[a][b], a, b];
      if (best < threshold) break;
      cl[bb] = make([...cl[bb].members, ...cl[ba].members]);
      cl.splice(ba, 1);
      S.splice(ba, 1);
      for (const row of S) row.splice(ba, 1);
      for (let k = 0; k < cl.length; k++) S[bb][k] = S[k][bb] = k === bb ? 1 : sim(cl[bb], cl[k]);
    }
  }
  return cl.map((c) => c.members);
}

/** Scenes without a usable clock: average linkage on content; big folders in blocks first. */
export function contentScenes(items: GroupItem[], idx: number[], threshold = SCENE_THRESHOLD): number[][] {
  if (idx.length <= BLOCK) return clusterScenes(items, idx.map((i) => [i]), threshold, { adjacentOnly: false });
  const first: number[][] = [];
  for (let k = 0; k < idx.length; k += BLOCK)
    first.push(...clusterScenes(items, idx.slice(k, k + BLOCK).map((i) => [i]), threshold, { adjacentOnly: false }));
  if (first.length > 2 * BLOCK) return first; // still too many; blocks stay as they are
  return clusterScenes(items, first, threshold, { adjacentOnly: false });
}

// ---------------------------------------------------------------------------------------------
// Level 3: person split

/**
 * Splits one scene where its main varying person changes. ordered: true when `scene` is in time order
 * (runs are cut where the subject changes); false: photos are grouped by subject.
 */
export function splitByPerson(items: GroupItem[], scene: number[], ordered: boolean): number[][] {
  // 1. identities: greedy clustering of every face against running identity centroids
  const ids: { sum: Float32Array; photos: Set<number> }[] = [];
  const faceId = new Map<number, number[]>(); // photo -> identity per face
  for (const i of scene) {
    const ppl = items[i].people ?? [];
    const got: number[] = [];
    for (const f of ppl) {
      let best = -1, bs = SAME_PERSON;
      for (const [k, id] of ids.entries()) {
        const c = cosine(f, unit(id.sum));
        if (c >= bs) [best, bs] = [k, c];
      }
      if (best < 0) {
        ids.push({ sum: Float32Array.from(f), photos: new Set() });
        best = ids.length - 1;
      } else for (let d = 0; d < f.length; d++) ids[best].sum[d] += f[d];
      ids[best].photos.add(i);
      got.push(best);
    }
    faceId.set(i, got);
  }
  const withFaces = scene.filter((i) => (items[i].people?.length ?? 0) > 0).length;
  if (withFaces < 2) return [scene];
  // 2. roles: constant people are in most photos; 3. subject = largest varying face of a photo
  const constant = new Set(ids.map((id, k) => (id.photos.size >= CONSTANT_SHARE * withFaces ? k : -1)).filter((k) => k >= 0));
  const subject = new Map<number, number>();
  for (const i of scene) {
    const got = faceId.get(i) ?? [];
    const w = items[i].faceWidths ?? [];
    const largest = Math.max(0, ...got.map((_, f) => w[f] ?? 1));
    let best = -1, bw = -1;
    for (const [f, k] of got.entries()) {
      const fw = w[f] ?? 1;
      if (constant.has(k) || fw < SUBJECT_MIN_SHARE * largest) continue;
      if (fw > bw) [best, bw] = [k, fw];
    }
    if (best >= 0) subject.set(i, best);
  }
  if (new Set(subject.values()).size < 2) return [scene];
  if (ordered) {
    // 4a. walk in time order; photos without a subject stay with the run they are in
    const out: number[][] = [];
    let cur: number | undefined;
    for (const i of scene) {
      const s = subject.get(i);
      if (!out.length || (s !== undefined && cur !== undefined && s !== cur)) out.push([]);
      if (s !== undefined) cur = s;
      out[out.length - 1].push(i);
    }
    return out;
  }
  // 4b. no clock: one group per subject; the rest join the photo they look most like
  const groups = new Map<number, number[]>();
  for (const i of scene) if (subject.has(i)) groups.set(subject.get(i)!, [...(groups.get(subject.get(i)!) ?? []), i]);
  const withSubject = [...subject.keys()];
  for (const i of scene) {
    if (subject.has(i)) continue;
    let best = withSubject[0], bs = -Infinity;
    for (const j of withSubject) {
      const s = look(items[i], items[j]);
      if (s > bs) [best, bs] = [j, s];
    }
    groups.get(subject.get(best)!)!.push(i);
  }
  return [...groups.values()].map((g) => g.sort((a, b) => scene.indexOf(a) - scene.indexOf(b)));
}

function unit(v: Float32Array) {
  let s = 0;
  for (const x of v) s += x * x;
  const k = 1 / (Math.sqrt(s) || 1);
  return v.map((x) => x * k);
}

// ---------------------------------------------------------------------------------------------
// The whole hierarchy

export type Structure = {
  trust: TimeTrust;
  /** display order: by shot time when trusted, otherwise by filename (input order) */
  order: number[];
  /** groups of photo indices at each fixed level, each group in display order */
  events: number[][];
  scenes: number[][];
  persons: number[][];
};

/** Times for photos without one, in a trusted folder: borrowed from the previous photo by filename. */
function fillTimes(times: (number | null)[]): number[] {
  const out = new Array<number>(times.length);
  let last = times.find((t) => t !== null) ?? 0;
  times.forEach((t, i) => {
    if (t !== null) last = t;
    out[i] = t ?? last;
  });
  return out;
}

/** Event, Scene and Person levels. Items are in filename order (their index is the photo id). */
export function buildStructure(items: GroupItem[], now?: number): Structure {
  const trust = checkTimes(items, now);
  const all = items.map((_, i) => i);
  if (!trust.trusted) {
    const scenes = sortGroups(contentScenes(items, all), all);
    const persons = scenes.flatMap((s) => splitByPerson(items, s, false));
    return { trust, order: all, events: [all], scenes, persons: sortGroups(persons, all) };
  }
  const t = fillTimes(trust.times);
  const order = [...all].sort((a, b) => t[a] - t[b] || a - b);
  const events = splitEvents(order, t, items.map((it) => it.meta?.gps ?? null));
  const scenes = events.flatMap((ev) => clusterScenes(items, ev.map((i) => [i]), SCENE_THRESHOLD, { adjacentOnly: true, times: t }));
  const persons = scenes.flatMap((s) => splitByPerson(items, s, true));
  return { trust, order, events, scenes, persons };
}

/** Bursts inside each person group, at the slider threshold. */
export function buildBursts(items: GroupItem[], st: Structure, threshold: number): number[][] {
  const out: number[][] = [];
  for (const g of st.persons) {
    for (let k = 0; k < g.length; k += BLOCK) {
      const part = g.slice(k, k + BLOCK);
      const S = similarity(part.map((i) => items[i]));
      if (st.trust.trusted) {
        // a burst is seconds, not minutes (only photos whose own time was trusted)
        for (let a = 0; a < part.length; a++)
          for (let b = 0; b < a; b++) {
            const ta = st.trust.times[part[a]], tb = st.trust.times[part[b]];
            if (ta !== null && tb !== null && Math.abs(ta - tb) > BURST_GAP_S) S[a][b] = S[b][a] = DIFFERENT_PEOPLE;
          }
      }
      out.push(...groupBursts(S, threshold).map((gr) => gr.map((x) => part[x])));
    }
  }
  return sortGroups(out, st.order);
}

/** Groups at a level, in display order. */
export function groupsAt(level: Level, st: Structure, bursts: number[][]): number[][] {
  return level === "event" ? st.events : level === "scene" ? st.scenes : level === "person" ? st.persons : bursts;
}

/** Orders photos inside each group and the groups themselves by the position of photos in `order`. */
export function sortGroups(groups: number[][], order: number[]): number[][] {
  const pos = new Map(order.map((i, k) => [i, k]));
  return groups
    .map((g) => [...g].sort((a, b) => pos.get(a)! - pos.get(b)!))
    .sort((a, b) => pos.get(a[0])! - pos.get(b[0])!);
}

/** Adjusted Rand index of two labelings (for the tests and the synthetic benchmark). */
export function ari(a: number[], b: number[]) {
  const n = a.length;
  const c2 = (x: number) => (x * (x - 1)) / 2;
  const tab = new Map<string, number>(), ra = new Map<number, number>(), rb = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    tab.set(`${a[i]},${b[i]}`, (tab.get(`${a[i]},${b[i]}`) ?? 0) + 1);
    ra.set(a[i], (ra.get(a[i]) ?? 0) + 1);
    rb.set(b[i], (rb.get(b[i]) ?? 0) + 1);
  }
  const sIj = [...tab.values()].reduce((s, x) => s + c2(x), 0);
  const sA = [...ra.values()].reduce((s, x) => s + c2(x), 0), sB = [...rb.values()].reduce((s, x) => s + c2(x), 0);
  const exp = (sA * sB) / Math.max(1, c2(n)), max = (sA + sB) / 2;
  return max === exp ? 1 : (sIj - exp) / (max - exp);
}

/** Group list -> one label per photo. */
export function labels(groups: number[][], n: number) {
  const out = new Array<number>(n).fill(-1);
  groups.forEach((g, k) => g.forEach((i) => (out[i] = k)));
  return out;
}

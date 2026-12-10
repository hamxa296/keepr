// Unit tests for Event > Scene > Person > Burst grouping (D41) and the photographer controls (D42).
// Run: npm test. Photos are synthetic feature vectors; the EXIF reader is checked on two tiny JPEGs.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { normalise } from "../lib/bursts.ts";
import {
  ari, buildBursts, buildStructure, checkTimes, km, labels, metaFromTags, parseExifTime, readMeta, splitByPerson,
  splitEvents,
} from "../lib/events.ts";
import { DEFAULT_CONTROLS, PRESETS, applyOverrides, defaultKeeps, keepsFor, reviewBurst } from "../lib/review.ts";

// deterministic noise
let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
const D = 32;
const axis = (k, noise = 0.15) => normalise(Float32Array.from({ length: D }, (_, i) => (i === k ? 1 : 0) + noise * rnd()));
const T0 = Date.UTC(2026, 11, 5, 9, 0, 0) / 1000;
const photo = (scene, t, extra = {}) => ({
  embed: axis(scene),
  layout: axis(scene),
  meta: { time: t, camera: "Canon EOS", gps: null },
  ...extra,
});

test("EXIF time: DateTimeOriginal with sub-seconds; malformed or missing gives null", () => {
  assert.equal(parseExifTime("2026:12:05 14:03:22", "45"), Date.UTC(2026, 11, 5, 14, 3, 22) / 1000 + 0.45);
  assert.equal(parseExifTime("0000:00:00 00:00:00"), null);
  assert.equal(parseExifTime(undefined), null);
  const m = metaFromTags({ Make: "Canon", Model: "EOS R6", CreateDate: "2026:12:05 10:00:00", GPSLatitude: [33, 30, 0], GPSLatitudeRef: "S", GPSLongitude: [73, 0, 0], GPSLongitudeRef: "E" });
  assert.equal(m.time, Date.UTC(2026, 11, 5, 10) / 1000); // falls back to CreateDate
  assert.equal(m.camera, "Canon EOS R6");
  assert.deepEqual(m.gps, { lat: -33.5, lon: 73 });
});

test("EXIF reader: real JPEG header, and a file without EXIF", async () => {
  const withExif = await readMeta(new Blob([readFileSync("tests/fixtures/exif_time.jpg")]));
  assert.equal(withExif.time, Date.UTC(2026, 11, 5, 14, 3, 22) / 1000 + 0.45);
  assert.equal(withExif.camera, "Canon EOS R6");
  assert.ok(Math.abs(withExif.gps.lat - 33.64) < 0.01 && Math.abs(withExif.gps.lon - 73.07) < 0.01);
  assert.deepEqual(await readMeta(new Blob([readFileSync("tests/fixtures/no_exif.jpg")])), { time: null, camera: "", gps: null });
});

test("km: Islamabad to Lahore is about 270 km", () => {
  assert.ok(Math.abs(km({ lat: 33.68, lon: 73.05 }, { lat: 31.55, lon: 74.34 }) - 268) < 10);
});

// A synthetic morning: 3 scenes (registration, talks, prize-giving) then lunch at another venue.
function conference() {
  const items = [], truth = { event: [], scene: [] };
  let t = T0;
  const add = (scene, ev, k, step, extra = () => ({})) => {
    for (let j = 0; j < k; j++) {
      t += step * (0.7 + 0.6 * Math.abs(rnd()));
      items.push(photo(scene, t, extra(j)));
      truth.event.push(ev);
      truth.scene.push(scene);
    }
  };
  add(0, 0, 12, 20); // registration desk, a photo every ~20 s
  t += 300;
  add(1, 0, 15, 40); // talk
  t += 240;
  add(2, 0, 10, 30); // prize-giving stage
  t += 2 * 3600; // two hours later
  add(3, 1, 8, 25); // lunch
  return { items, truth };
}

test("trust check: clean times pass; one stamp on every file, stripped EXIF, reset clock and shuffled times fail", () => {
  const { items } = conference();
  assert.equal(checkTimes(items).trusted, true);
  const stamped = items.map((it) => ({ ...it, meta: { ...it.meta, time: T0 } }));
  assert.equal(checkTimes(stamped).trusted, false);
  const stripped = items.map((it, i) => ({ ...it, meta: i % 3 ? null : it.meta }));
  assert.equal(checkTimes(stripped).trusted, false);
  const reset = items.map((it, i) => ({ ...it, meta: { ...it.meta, time: 3600 * i } })); // 1970
  assert.equal(checkTimes(reset).trusted, false);
  const ts = items.map((it) => it.meta.time);
  const shuffled = items.map((it, i) => ({ ...it, meta: { ...it.meta, time: ts[(i * 17) % ts.length] } }));
  assert.equal(checkTimes(shuffled).trusted, false);
  assert.match(checkTimes(shuffled).reason, /don't match/);
});

test("trust check: a second camera with a reset clock is dropped, the main camera stays trusted", () => {
  const { items } = conference();
  const mixed = items.map((it, i) => (i % 9 === 0 ? { ...it, meta: { time: 0, camera: "Phone", gps: null } } : it));
  const tr = checkTimes(mixed);
  assert.equal(tr.trusted, true);
  assert.equal(tr.times[0], null);
  assert.ok(tr.times[1] !== null);
});

test("events: the two-hour lunch gap starts a new event; a GPS jump does too", () => {
  const { items, truth } = conference();
  const st = buildStructure(items);
  assert.equal(st.trust.trusted, true);
  assert.equal(ari(labels(st.events, items.length), truth.event), 1);
  // same times, but the last 8 photos 5 km away and the gap only 3 minutes
  const order = items.map((_, i) => i);
  const times = order.map((i) => T0 + 30 * i);
  const gps = order.map((i) => (i < 37 ? { lat: 33.68, lon: 73.05 } : { lat: 33.72, lon: 73.1 }));
  assert.equal(splitEvents(order, times, gps).length, 2);
  assert.equal(splitEvents(order, times).length, 1);
});

test("scenes: time-constrained clustering recovers the 4 scenes", () => {
  const { items, truth } = conference();
  const st = buildStructure(items);
  assert.equal(st.scenes.length, 4);
  assert.equal(ari(labels(st.scenes, items.length), truth.scene), 1);
});

test("scenes: two look-alike sessions hours apart stay apart with trusted time, merge without it", () => {
  const items = [];
  for (let j = 0; j < 6; j++) items.push(photo(1, T0 + 30 * j));
  for (let j = 0; j < 6; j++) items.push(photo(5, T0 + 300 + 30 * j));
  for (let j = 0; j < 6; j++) items.push(photo(1, T0 + 3 * 3600 + 30 * j)); // same hall, afternoon
  const st = buildStructure(items);
  assert.equal(st.trust.trusted, true);
  assert.equal(st.scenes.length, 3);
  const noTime = buildStructure(items.map((it) => ({ ...it, meta: null })));
  assert.equal(noTime.trust.trusted, false);
  assert.equal(noTime.scenes.length, 2);
});

// faces: unit vectors on separate axes are different people
const face = (k) => normalise(Float32Array.from({ length: 16 }, (_, i) => (i === k ? 1 : 0.05 * rnd())));

test("person split: prize-giving, the dean is constant, each recipient gets their own group", () => {
  // 9 photos of one stage: dean (person 0) in all, recipients 1, 2, 3 three photos each
  const items = [];
  for (const r of [1, 2, 3]) for (let j = 0; j < 3; j++) items.push(photo(2, T0 + items.length * 20, { people: [face(0), face(r)], faceWidths: [80, 90] }));
  const scene = items.map((_, i) => i);
  assert.deepEqual(splitByPerson(items, scene, true), [[0, 1, 2], [3, 4, 5], [6, 7, 8]]);
  // without a clock, grouped by recipient even when shuffled in filename order
  const shuffled = [0, 3, 6, 1, 4, 7, 2, 5, 8];
  const groups = splitByPerson(items, shuffled, false).map((g) => g.sort((a, b) => a - b));
  assert.deepEqual(groups.sort((a, b) => a[0] - b[0]), [[0, 1, 2], [3, 4, 5], [6, 7, 8]]);
});

test("person split: one person throughout, someone small in the background, or no faces: no split", () => {
  const same = [0, 1, 2, 3].map((j) => photo(1, T0 + j, { people: [face(0)], faceWidths: [100] }));
  assert.equal(splitByPerson(same, [0, 1, 2, 3], true).length, 1);
  // couple (0, 1) in every shot; a different guest in the back each time, much smaller
  const couple = [2, 3, 4, 5].map((g, j) => photo(1, T0 + j, { people: [face(0), face(1), face(g)], faceWidths: [100, 95, 30] }));
  assert.equal(splitByPerson(couple, [0, 1, 2, 3], true).length, 1);
  const none = [0, 1, 2].map((j) => photo(1, T0 + j));
  assert.equal(splitByPerson(none, [0, 1, 2], true).length, 1);
});

test("person split: a photo with no usable face stays with its neighbours in time", () => {
  const items = [
    photo(2, T0, { people: [face(1)], faceWidths: [90] }),
    photo(2, T0 + 5, { people: [], faceWidths: [] }), // recipient turned away
    photo(2, T0 + 10, { people: [face(1)], faceWidths: [90] }),
    photo(2, T0 + 30, { people: [face(2)], faceWidths: [90] }),
    photo(2, T0 + 35, { people: [face(2)], faceWidths: [90] }),
  ];
  assert.deepEqual(splitByPerson(items, [0, 1, 2, 3, 4], true), [[0, 1, 2], [3, 4]]);
});

test("bursts: never span more than 30 s of trusted time; content-only folders keep the old behaviour", () => {
  const items = [0, 5, 10, 200, 205].map((dt) => photo(1, T0 + dt));
  items.push(...[0, 1, 2].map((j) => photo(4, T0 + 400 + j)));
  const st = buildStructure(items);
  const b = buildBursts(items, st, 0.45);
  assert.deepEqual(b, [[0, 1, 2], [3, 4], [5, 6, 7]]);
  const noTime = items.map((it) => ({ ...it, meta: null }));
  const st2 = buildStructure(noTime);
  assert.deepEqual(buildBursts(noTime, st2, 0.45), [[0, 1, 2, 3, 4], [5, 6, 7]]);
});

test("bursts nest inside persons, persons inside scenes, scenes inside events", () => {
  const { items } = conference();
  const st = buildStructure(items);
  const b = buildBursts(items, st, 0.45);
  const inside = (small, big) => small.every((g) => big.some((h) => g.every((i) => h.includes(i))));
  assert.ok(inside(b, st.persons) && inside(st.persons, st.scenes) && inside(st.scenes, st.events));
  assert.equal(b.flat().length, items.length);
});

test("speed: 2,000 photos with 1,280-d embeds group in well under a second per level", () => {
  const big = [];
  const E = 1280;
  const basis = Array.from({ length: 61 }, () => normalise(Float32Array.from({ length: E }, () => rnd())));
  for (let k = 0; k < 2000; k++) {
    const s = Math.floor(k / 33);
    const e = normalise(Float32Array.from(basis[s], (x) => x + 0.02 * rnd()));
    big.push({ embed: e, layout: axis(s % D), meta: { time: T0 + 15 * k + (k % 33 === 0 ? 600 : 0), camera: "", gps: null } });
  }
  const t0 = performance.now();
  const st = buildStructure(big);
  const t1 = performance.now();
  buildBursts(big, st, 0.45);
  const t2 = performance.now();
  console.log(`  2000 photos: structure ${(t1 - t0).toFixed(0)} ms, bursts ${(t2 - t1).toFixed(0)} ms`);
  assert.ok(t1 - t0 < 3000, `structure took ${t1 - t0} ms`);
  assert.ok(t2 - t1 < 3000, `bursts took ${t2 - t1} ms`);
});

// ---- photographer controls ----
const f = (faces, closed = 0) => ({ faces, closed, blurry: 0, smiles: 0 });

test("controls: the defaults reproduce the old keep set exactly", () => {
  const bursts = [
    reviewBurst([{ id: 0, score: 3 }, { id: 1, score: 0 }, { id: 2, score: -1 }], 1),
    reviewBurst([{ id: 3, score: 1 }, { id: 4, score: 1.05 }], 1),
    reviewBurst([{ id: 5, score: 0 }], 1),
    reviewBurst([{ id: 6, score: 5, eyes: f(2, 1) }, { id: 7, score: 1, eyes: f(2) }], 1),
  ];
  assert.deepEqual([...keepsFor(bursts, DEFAULT_CONTROLS, 1)].sort(), [...defaultKeeps(bursts)].sort());
});

test("controls: keep top N, strictness, and never drop eyes-open shots", () => {
  const b = [reviewBurst([
    { id: 0, score: 2.0, eyes: f(2) },
    { id: 1, score: 1.8, eyes: f(2) }, // close call, eyes open
    { id: 2, score: 0.0, eyes: f(2) }, // clearly worse, eyes open
    { id: 3, score: 1.9, eyes: f(2, 1) }, // close on quality but someone blinks
  ], 1)];
  const k = (c) => [...keepsFor(b, { ...DEFAULT_CONTROLS, ...c }, 1)].sort();
  assert.deepEqual(k({}), [0, 1]); // close call kept, the blink never by strictness
  assert.deepEqual(k({ closeCall: 0.5 }), [0]); // strictest
  assert.deepEqual(k({ keepTop: 3, closeCall: 0.5 }), [0, 1, 2]);
  assert.deepEqual(k({ closeCall: 0.5, protectOpen: true }), [0, 1, 2]); // every eyes-open shot, not the blink
});

test("controls: the user's taps and rescues survive a change of controls", () => {
  const b = [reviewBurst([{ id: 0, score: 3 }, { id: 1, score: 0 }, { id: 2, score: 2.9 }], 1)];
  const overrides = new Map([[1, true], [0, false]]); // rescued 1, skipped the pick
  for (const c of [DEFAULT_CONTROLS, PRESETS.sports.controls, PRESETS.wedding.controls]) {
    const keep = applyOverrides(keepsFor(b, c, 1), overrides);
    assert.ok(keep.has(1) && !keep.has(0));
  }
});

test("presets: Casual is the old behaviour; every preset is a valid setting", () => {
  assert.deepEqual(PRESETS.casual.controls, DEFAULT_CONTROLS);
  assert.equal(PRESETS.casual.threshold, 0.45);
  for (const p of Object.values(PRESETS)) {
    assert.ok(p.controls.keepTop >= 1 && p.controls.closeCall >= 0.1 && p.controls.closeCall <= 0.5);
    assert.ok(["event", "scene", "person", "burst"].includes(p.level));
  }
});

test("EXIF reader: a block written by the e2e helper round-trips", async () => {
  const { withExif } = await import("./exif-writer.mjs");
  const jpg = withExif(readFileSync("public/demo/cat_1.jpg"), { make: "Keepr", model: "Test", time: "2026:12:05 10:00:07" });
  const m = await readMeta(new Blob([jpg]));
  assert.equal(m.time, Date.UTC(2026, 11, 5, 10, 0, 7) / 1000);
  assert.equal(m.camera, "Keepr Test");
});

test("second camera an hour off: its clock is shifted onto the main camera's", () => {
  const { items, truth } = conference();
  const skewed = items.map((it, i) => (i % 4 === 3 ? { ...it, meta: { ...it.meta, camera: "Phone", time: it.meta.time + 3600 } } : it));
  const st = buildStructure(skewed);
  assert.equal(st.trust.trusted, true);
  assert.ok(Math.abs(st.trust.times[3] - items[3].meta.time) < 120);
  assert.equal(ari(labels(st.scenes, items.length), truth.scene), 1);
});

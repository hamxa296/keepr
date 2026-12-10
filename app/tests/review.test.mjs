// Unit tests for burst grouping and the review verdicts. Run: npm test (node's built-in runner).
import { test } from "node:test";
import assert from "node:assert/strict";
import { cosine, differentPeople, groupBursts, normalise, similarity, NOT_SURE_BELOW } from "../lib/bursts.ts";
import { defaultKeeps, reviewBurst } from "../lib/review.ts";

const v = (...xs) => normalise(Float32Array.from(xs));

test("normalise gives unit length and cosine of a vector with itself is 1", () => {
  const a = v(3, 4);
  assert.ok(Math.abs(cosine(a, a) - 1) < 1e-6);
});

test("two clear scenes become two groups, in input order", () => {
  const items = [
    { embed: v(1, 0, 0), layout: v(1, 0.1) },
    { embed: v(0, 1, 0), layout: v(-1, 0.1) },
    { embed: v(0.95, 0.05, 0), layout: v(1, 0.2) },
    { embed: v(0.05, 0.95, 0), layout: v(-1, 0.2) },
  ];
  assert.deepEqual(groupBursts(similarity(items), 0.45), [[0, 2], [1, 3]]);
});

test("threshold above every similarity keeps every photo alone; very low threshold merges all", () => {
  const items = [0, 1, 2].map((i) => ({ embed: v(1, i), layout: v(1, i) }));
  const S = similarity(items);
  assert.equal(groupBursts(S, 1.01).length, 3);
  assert.equal(groupBursts(S, -1).length, 1);
});

test("average linkage does not chain: a bridge photo does not join two far scenes", () => {
  // a and c are far apart; b sits between. Single linkage would merge all three at t=0.6.
  const items = [
    { embed: v(1, 0), layout: v(1, 0) },
    { embed: v(1, 1), layout: v(1, 1) },
    { embed: v(0, 1), layout: v(0, 1) },
  ];
  assert.equal(groupBursts(similarity(items), 0.6).length, 2);
});

test("without embed, grouping falls back to colour layout", () => {
  const items = [
    { embed: null, layout: v(1, 0) },
    { embed: null, layout: v(0.99, 0.05) },
  ];
  assert.equal(groupBursts(similarity(items), 0.9).length, 1);
});

test("verdicts: single, Best when the gap is clear, Not sure on a toss-up", () => {
  assert.equal(reviewBurst([{ id: 0, score: 1 }]).verdict, "single");
  const clear = reviewBurst([{ id: 0, score: 0 }, { id: 1, score: 3 }], 1.49);
  assert.equal(clear.verdict, "best");
  assert.equal(clear.ranked[0].id, 1);
  assert.ok(clear.p >= NOT_SURE_BELOW);
  const toss = reviewBurst([{ id: 0, score: 1.0 }, { id: 1, score: 1.1 }], 1.49);
  assert.equal(toss.verdict, "not-sure");
});

test("default keeps: Best only, both top two when Not sure, singles kept", () => {
  const bursts = [
    reviewBurst([{ id: 0, score: 3 }, { id: 1, score: 0 }, { id: 2, score: -1 }], 1),
    reviewBurst([{ id: 3, score: 1 }, { id: 4, score: 1.05 }], 1),
    reviewBurst([{ id: 5, score: 0 }], 1),
  ];
  assert.deepEqual([...defaultKeeps(bursts)].sort(), [0, 3, 4, 5]);
});

const f = (faces, closed = 0, blurry = 0, smiles = 0) => ({ faces, closed, blurry, smiles });

test("faces first: fewer closed eyes beats a higher quality score", () => {
  const b = reviewBurst([{ id: 0, score: 5, eyes: f(2, 1) }, { id: 1, score: 1, eyes: f(2, 0) }], 1);
  assert.equal(b.ranked[0].id, 1);
  assert.equal(b.verdict, "best");
  assert.equal(b.p, null);
});

test("faces first: everyone blinks somewhere, pick the fewest closed, then quality", () => {
  const b = reviewBurst([
    { id: 0, score: 9, eyes: f(4, 3) },
    { id: 1, score: 1, eyes: f(4, 1) },
    { id: 2, score: 2, eyes: f(4, 1) },
  ], 1);
  assert.deepEqual(b.ranked.map((r) => r.id), [2, 1, 0]);
  assert.ok(b.p !== null); // tie on faces: quality decides, with its calibrated chance
});

test("faces first: a hidden face counts as a bad face", () => {
  // photo 0 shows only 2 of the 3 people (one covered), photo 1 shows all 3 with one blink
  const b = reviewBurst([{ id: 0, score: 9, eyes: f(2, 0) }, { id: 1, score: 1, eyes: f(3, 1) }], 1);
  assert.deepEqual(b.faces.map((x) => x.bad), [1, 1]); // tie on bad faces, so quality decides
  assert.equal(b.ranked[0].id, 0);
  const c = reviewBurst([{ id: 0, score: 9, eyes: f(2, 0) }, { id: 1, score: 1, eyes: f(3, 0) }], 1);
  assert.equal(c.ranked[0].id, 1);
  assert.equal(c.faces[1].hidden, 1);
});

test("faces first: a face the face-state model sees as covered counts as hidden (D37)", () => {
  // same 2 faces in both; in photo 0 one is behind a hand
  const b = reviewBurst([{ id: 0, score: 9, eyes: { ...f(2, 0), covered: 1 } }, { id: 1, score: 1, eyes: f(2, 0) }], 1);
  assert.equal(b.ranked[0].id, 1);
  assert.equal(b.faces[1].hidden, 1);
});

test("faces first: blur, then smiles, break ties; no face check counts as fine", () => {
  const b = reviewBurst([
    { id: 0, score: 9, eyes: f(1, 0, 1) },
    { id: 1, score: 1, eyes: f(2, 0, 0, 0) },
    { id: 2, score: 0, eyes: f(2, 0, 0, 2) },
    { id: 3, score: 3, eyes: null },
  ], 1);
  assert.deepEqual(b.ranked.map((r) => r.id), [2, 3, 1, 0]);
});

// face-ID vectors: unit vectors on separate axes are different people (cosine 0)
const person = (k, noise = 0) => normalise(Float32Array.from({ length: 8 }, (_, i) => (i === k ? 1 : noise)));

test("person split: a new or swapped person splits, someone leaving the frame does not", () => {
  const A = person(0), A2 = person(0, 0.1), B = person(1), C = person(2);
  assert.equal(differentPeople([A], [A2]), false); // same person, slightly different shot
  assert.equal(differentPeople([A], [B]), true); // portrait of A, then of B in the same spot
  assert.equal(differentPeople([A, B], [A, C]), true); // presenter A stays, recipient changes
  assert.equal(differentPeople([A, B], [A]), false); // B turned away or stepped out
  assert.equal(differentPeople([A], null), false); // no faces checked: no opinion
  assert.equal(differentPeople([], [B]), false);
});

test("person split: photos of different people never share a burst, even at the loosest slider", () => {
  const layout = normalise(Float32Array.from({ length: 6 }, (_, i) => i + 1)); // identical scene
  const items = [
    { embed: null, layout, people: [person(0)] },
    { embed: null, layout, people: [person(0, 0.1)] },
    { embed: null, layout, people: [person(1)] },
    { embed: null, layout, people: null }, // no faces: joins whichever group by scene alone
  ];
  const groups = groupBursts(similarity(items), 0.3);
  assert.equal(groups.length, 2);
  assert.deepEqual(groups.find((g) => g.includes(0)).filter((i) => i < 3), [0, 1]);
  assert.ok(!groups.find((g) => g.includes(2)).includes(0));
});

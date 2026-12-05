// Unit tests for burst grouping and the review verdicts. Run: npm test (node's built-in runner).
import { test } from "node:test";
import assert from "node:assert/strict";
import { cosine, groupBursts, normalise, similarity, NOT_SURE_BELOW } from "../lib/bursts.ts";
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

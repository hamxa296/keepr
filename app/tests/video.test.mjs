// Unit tests for the video best-frame helpers. Run: npm test (node's built-in runner).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  VIDEO, flipTensor, frameFileName, grey, laplacianVar, rankByScore, sampleTimes, selectCandidates,
} from "../lib/video.ts";

test("short clip is sampled at 4 fps, long clip down to about 30 frames", () => {
  assert.deepEqual(sampleTimes(1), [0, 0.25, 0.5, 0.75]);
  const long = sampleTimes(60);
  assert.equal(long.length, 30);
  assert.equal(long[1], 2);
  assert.deepEqual(sampleTimes(Infinity), [0]);
});

test("grey + Laplacian: a flat image has zero variance, a checkerboard a large one", () => {
  const w = 8, h = 8;
  const flat = new Uint8ClampedArray(w * h * 4).fill(128);
  assert.equal(laplacianVar(grey(flat, w, h), w, h), 0);
  const board = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) board.fill((i % w + Math.floor(i / w)) % 2 ? 255 : 0, i * 4, i * 4 + 4);
  assert.ok(laplacianVar(grey(board, w, h), w, h) > 1000);
});

const small = (v) => new Float32Array(16).fill(v);
const frame = (t, v, sharp, score = 0) => ({ t, small: small(v), sharp, score });

test("near-duplicates keep the sharpest of the run, not the first", () => {
  // frames 0-2 are the same moment (blurry, then sharp), frame 3 is a new moment
  const f = [frame(0, 100, 10), frame(0.25, 100.5, 50), frame(0.5, 101, 30), frame(0.75, 160, 40)];
  assert.deepEqual(selectCandidates(f), [1, 3]);
});

test("frames much blurrier than the clip median are dropped, but never below top-k", () => {
  const f = [frame(0, 0, 100), frame(1, 50, 100), frame(2, 100, 100), frame(3, 150, 5)];
  assert.deepEqual(selectCandidates(f), [0, 1, 2]);
  // median 100: the blur filter alone would leave 2 frames, fewer than top-3, so the 3 sharpest are kept
  const tooFew = [frame(0, 0, 100), frame(1, 50, 100), frame(2, 100, 1)];
  assert.equal(selectCandidates(tooFew).length, VIDEO.top);
});

test("ranking is by Keepr score, best first", () => {
  const f = [frame(0, 0, 1, 0.1), frame(1, 50, 1, 0.9), frame(2, 100, 1, 0.5)];
  assert.deepEqual(rankByScore(f, [0, 1, 2]), [1, 2, 0]);
});

test("flipTensor mirrors each row of each channel and is its own inverse", () => {
  const size = 3;
  const d = Float32Array.from({ length: 3 * size * size }, (_, i) => i);
  const f = flipTensor(d, size);
  assert.deepEqual(Array.from(f.slice(0, 3)), [2, 1, 0]);
  assert.deepEqual(Array.from(flipTensor(f, size)), Array.from(d));
});

test("frame file name", () => {
  assert.equal(frameFileName("clip.final.mp4", 3.2), "clip.final_3.20s.jpg");
});

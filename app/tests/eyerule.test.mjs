// Unit tests for the closed-eye rule (D45). Run: npm test.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BLINK_CLOSED, EAR_OPEN, eyesShut } from "../lib/eyerule.ts";

test("a face is flagged only when both the lid geometry and the blink score read closed", () => {
  assert.equal(eyesShut(0.1, 0.8), true);
  assert.equal(eyesShut(0.1, 0.05), false); // narrow lids (a smile, a squint) but no blink
  assert.equal(eyesShut(0.3, 0.8), false); // open lids: the blink score alone never flags
  assert.equal(eyesShut(0.3, 0.05), false);
});

test("thresholds are the D20 fits and sit on the closed side at equality", () => {
  assert.equal(EAR_OPEN, 0.204);
  assert.equal(BLINK_CLOSED, 0.2872);
  assert.equal(eyesShut(EAR_OPEN, 1), false);
  assert.equal(eyesShut(EAR_OPEN - 1e-6, BLINK_CLOSED), true);
  assert.equal(eyesShut(EAR_OPEN - 1e-6, BLINK_CLOSED - 1e-6), false);
});

test("without a blink score the EAR rule decides alone, as before", () => {
  assert.equal(eyesShut(0.1, null), true);
  assert.equal(eyesShut(0.1, NaN), true);
  assert.equal(eyesShut(0.3, null), false);
});

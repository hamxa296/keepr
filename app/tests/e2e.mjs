// End-to-end check of the main page on the sample photos, plus screenshots for the report.
// Needs the app running (npm run build && npm start) and Playwright with Chromium:
//   npm i --no-save playwright && npx playwright install chromium   (once, on a laptop)
//   node tests/e2e.mjs [http://localhost:3000] [out_dir]
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright"); // also finds a global install via NODE_PATH
import assert from "node:assert/strict";
import { mkdirSync, readFileSync } from "node:fs";
import { exifTime, withExif } from "./exif-writer.mjs";

const base = process.argv[2] ?? "http://localhost:3000";
const out = process.argv[3] ?? "../docs/figures/app";
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 2, acceptDownloads: true });
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => m.type() === "error" && !m.text().startsWith("INFO:") && errors.push(m.text())); // MediaPipe logs INFO to console.error

await page.goto(base);
await page.getByText("Model ready").waitFor({ timeout: 60_000 });
await page.screenshot({ path: `${out}/home.png` });

const t0 = Date.now();
await page.getByRole("button", { name: /Try sample photos/ }).click();
await page.getByTestId("summary").waitFor({ timeout: 180_000 });
const secs = (Date.now() - t0) / 1000;
const summary = (await page.getByTestId("summary").textContent()).replace(/\s+/g, " ");
console.log(`sample run: ${summary} (${secs.toFixed(1)} s wall clock)`);

// 4 scenes x 5 shots. No burst may mix two scenes. The D19 defaults (tuned on real Phototriage
// bursts) may split a synthetic scene whose shots differ a lot (dark, noisy), so allow up to 6 groups.
const scenes = await page.getByTestId("burst").evaluateAll((els) =>
  els.map((e) => [...new Set([...e.querySelectorAll("li img")].map((i) => i.alt.split("_")[0]))]),
);
console.log(`groups: ${scenes.map((s, i) => `${s.join("+")}(${i})`).join(" ")}`);
assert.ok(scenes.every((s) => s.length === 1), "a burst mixes two scenes");
assert.ok(scenes.length >= 4 && scenes.length <= 6, `${scenes.length} groups`);
for (const b of await page.getByTestId("burst").all()) {
  const alts = await b.locator("li img").evaluateAll((els) => els.map((e) => e.alt));
  const first = alts[0];
  const badges = await b.locator("li span.absolute.left-2").allTextContents();
  console.log(`  ${first.padEnd(16)} ranked first, badges: ${badges.join(", ") || "-"}`);
  console.log(`    order: ${alts.join(", ")}`);
  // with the clean shot (_1) in the burst, a blurred one (2 = motion blur, 4 = defocus) must not win
  if (alts.some((a) => a.endsWith("_1.jpg"))) assert.ok(!/_(2|4)\.jpg$/.test(first), `${first} ranked first`);
}
// blurred faces must be skipped by the eye check, not flagged (astronaut_2 and _4 are blurred)
assert.equal(await page.locator("li", { hasText: "Eyes closed" }).count(), 0, "eye flag on the sample set");
await page.screenshot({ path: `${out}/review.png`, fullPage: true });

// keep/skip toggles and the counter
const before = Number((await page.getByTestId("summary").textContent()).match(/keeping (\d+)/)[1]);
await page.getByTestId("burst").first().locator("li button").nth(2).click();
const after = Number((await page.getByTestId("summary").textContent()).match(/keeping (\d+)/)[1]);
assert.equal(after, before + 1);

// zip download holds the kept photos
const [dl] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: /Download \d+ kept/ }).click()]);
console.log(`download: ${dl.suggestedFilename()}`);
assert.equal(dl.suggestedFilename(), `keepr-${after}-photos.zip`);

// strict slider splits bursts
await page.getByLabel("Grouping strictness").fill("0.8");
const strict = await page.getByTestId("burst").count();
console.log(`strict 0.80: ${strict} groups`);
assert.ok(strict > 4);

// closed-eye check: an open and a painted-shut copy of the same portrait
await page.getByLabel("Grouping strictness").fill("0.45");
await page.getByRole("button", { name: "Start over" }).click();
await page.getByTestId("pick-photos").setInputFiles(["tests/fixtures/astro_open.jpg", "tests/fixtures/astro_closed.jpg"]);
await page.getByTestId("summary").waitFor({ timeout: 60_000 });
const flagged = await page.locator("li", { hasText: "Eyes closed" }).locator("img").evaluateAll((els) => els.map((e) => e.alt));
console.log(`eyes closed flagged on: ${flagged.join(", ")}`);
assert.deepEqual(flagged, ["astro_closed.jpg"]);
assert.match((await page.getByTestId("summary").textContent()).replace(/\s+/g, " "), /1 burst from 2 photos/); // same person: not split
const picked = await page.getByTestId("burst").first().locator("li img").first().getAttribute("alt");
console.log(`picked: ${picked}`);
assert.equal(picked, "astro_open.jpg"); // closed eyes lose, whatever the quality score
await page.screenshot({ path: `${out}/eyes.png` });

// small faces (D35): the same portrait shrunk into a big frame (face ~6% of the short side, like a
// full-body or stage shot) must still be checked, so the open-eyes copy wins
await page.getByRole("button", { name: "Start over" }).click();
await page.getByTestId("pick-photos").setInputFiles(["tests/fixtures/far_closed.jpg", "tests/fixtures/far_open.jpg"]);
await page.getByTestId("summary").waitFor({ timeout: 60_000 });
const farPick = await page.getByTestId("burst").first().locator("li img").first().getAttribute("alt");
console.log(`small faces picked: ${farPick}`);
assert.equal(farPick, "far_open.jpg");

// photographer controls and presets (D42)
await page.getByRole("button", { name: "Start over" }).click();
await page.getByRole("button", { name: /Try sample photos/ }).click();
await page.getByTestId("summary").waitFor({ timeout: 180_000 });
const keeping = async () => Number((await page.getByTestId("summary").textContent()).match(/keeping (\d+)/)[1]);
const k0 = await keeping();
await page.getByLabel("Keep top N per group").selectOption("2");
const k2 = await keeping();
console.log(`controls: keep top 1 -> ${k0} kept, keep top 2 -> ${k2} kept`);
assert.ok(k2 > k0);
await page.getByRole("button", { name: "Casual", exact: true }).click();
assert.equal(await keeping(), k0);
await page.getByLabel("Keep strictness").fill("0.5");
assert.ok((await keeping()) <= k0);
await page.getByRole("button", { name: "Casual", exact: true }).click();
const tray = page.getByTestId("rejected");
await tray.locator("summary").click();
const rescuedName = await tray.locator("li img").first().getAttribute("alt");
await tray.getByRole("button", { name: "Rescue" }).first().click();
assert.equal(await keeping(), k0 + 1);
await page.getByRole("button", { name: "Sports", exact: true }).click();
await page.getByRole("button", { name: "Wedding", exact: true }).click();
const stillKept = await page.locator("li button[aria-pressed=true] img").evaluateAll((els) => els.map((e) => e.alt));
assert.ok(stillKept.includes(rescuedName), "rescued photo dropped after a preset change");
console.log(`rescued ${rescuedName}; still kept after Sports -> Wedding`);
await page.screenshot({ path: `${out}/controls.png` });

// event grouping (D41): the sample scenes given camera shot times; rocket shots 3 hours later
const names = JSON.parse(readFileSync("public/demo/index.json", "utf8"));
const startOf = { astronaut: 0, cat: 60, coffee: 120, rocket: 3 * 3600 };
const timed = (stamp) =>
  names.map((n, k) => ({
    name: n,
    mimeType: "image/jpeg",
    buffer: withExif(readFileSync(`public/demo/${n}`), { time: stamp ? "2026:12:05 10:00:00" : exifTime("2026-12-05T10:00:00Z", startOf[n.split("_")[0]] + (k % 6)) }),
  }));
await page.getByRole("button", { name: "Casual", exact: true }).click();
await page.getByRole("button", { name: "Start over" }).click();
await page.getByTestId("pick-photos").setInputFiles(timed(false));
await page.getByTestId("summary").waitFor({ timeout: 180_000 });
await page.getByRole("radio", { name: "Event" }).click();
const evSummary = (await page.getByTestId("summary").textContent()).replace(/\s+/g, " ");
console.log(`events: ${evSummary}`);
assert.match(evSummary, /^2 events from 21 photos/);
await page.getByRole("radio", { name: "Scene" }).click();
const sceneSets = await page.getByTestId("burst").evaluateAll((els) =>
  els.map((e) => [...new Set([...e.querySelectorAll("li img")].map((i) => i.alt.split("_")[0]))]),
);
console.log(`scenes: ${sceneSets.map((s) => s.join("+")).join(" ")}`);
assert.ok(sceneSets.every((s) => s.length === 1), "a scene mixes two subjects");
assert.ok(sceneSets.length >= 4 && sceneSets.length <= 6);
assert.equal(await page.getByTestId("time-note").count(), 0);
await page.screenshot({ path: `${out}/events.png` });
// the same photos with one time stamped on every file (a transfer): content only, Event level off
await page.getByRole("button", { name: "Start over" }).click();
await page.getByTestId("pick-photos").setInputFiles(timed(true));
await page.getByTestId("summary").waitFor({ timeout: 180_000 });
assert.match(await page.getByTestId("time-note").textContent(), /look wrong/);
assert.ok(await page.getByRole("radio", { name: "Event" }).isDisabled());
console.log("stamped folder: time check fired, Event level disabled");

// phone layout
const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3 });
const p2 = await phone.newPage();
await p2.goto(base);
await p2.getByText("Model ready").waitFor({ timeout: 60_000 });
await p2.getByRole("button", { name: /Try sample photos/ }).click();
await p2.getByTestId("summary").waitFor({ timeout: 180_000 });
await p2.screenshot({ path: `${out}/review_phone.png` });

// lab still loads
await page.goto(`${base}/lab`);
await page.getByRole("heading", { name: "Lab" }).waitFor();

assert.deepEqual(errors, [], `console errors: ${errors.join(" | ")}`);
console.log("e2e: all checks passed");
await browser.close();

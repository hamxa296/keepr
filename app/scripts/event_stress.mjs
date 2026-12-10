// Synthetic stress test for event grouping (D41): a made-up conference day with known event / scene /
// person labels, scored under the design's corruptions (D24 section 4) and three ablations.
// Synthetic features only (no real photos): it checks the logic, not real-world accuracy.
//   node scripts/event_stress.mjs  ->  ../results/event_grouping/synthetic_stress.{json,md}
import { mkdirSync, writeFileSync } from "node:fs";
import { normalise } from "../lib/bursts.ts";
import { ari, buildStructure, labels } from "../lib/events.ts";

let seed = 42;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
const E = 256, L = 192, F = 64;
const vec = (n) => normalise(Float32Array.from({ length: n }, () => rnd()));
const near = (v, noise) => normalise(Float32Array.from(v, (x) => x + noise * rnd()));
const T0 = Date.UTC(2026, 11, 5, 8, 30) / 1000;

function makeDay() {
  const items = [], truth = { event: [], scene: [], person: [] };
  const hall = { e: vec(E), l: vec(L) }; // the main hall looks the same all day
  const dean = vec(F);
  let t = T0, scene = 0, person = 0;
  const shoot = (ev, look, k, step, faces) => {
    for (let j = 0; j < k; j++) {
      t += step * (0.5 + Math.abs(rnd()));
      const f = faces?.(j);
      items.push({ embed: near(look.e, 0.045), layout: near(look.l, 0.06), people: f?.people ?? [], faceWidths: f?.widths ?? [], meta: { time: t, camera: j % 4 === 3 ? "Phone" : "DSLR", gps: null } });
      truth.event.push(ev);
      truth.scene.push(scene);
      truth.person.push(f?.subject ?? -1);
    }
    scene++;
  };
  // morning: registration, then 4 talks in the hall (one speaker each), then a prize-giving with 5 recipients
  shoot(0, { e: vec(E), l: vec(L) }, 25, 15);
  t += 240;
  for (let s = 0; s < 4; s++) {
    const sp = vec(F), pid = person++;
    shoot(0, hall, 18, 30, () => ({ people: [near(sp, 0.05)], widths: [90], subject: pid }));
    scene--; // same hall: one scene, split by person
    t += 60;
  }
  scene++;
  t += 300;
  const stage = { e: vec(E), l: vec(L) };
  for (let r = 0; r < 5; r++) {
    const rec = vec(F), pid = person++;
    shoot(0, stage, 6, 8, () => ({ people: [near(dean, 0.05), near(rec, 0.05)], widths: [80, 95], subject: pid }));
    scene--;
    t += 20;
  }
  scene++;
  // lunch in another building, 90 minutes later
  t += 5400;
  shoot(1, { e: vec(E), l: vec(L) }, 30, 20);
  // afternoon session back in the same-looking hall, 2 hours later: a new event
  t += 7200;
  for (let s = 0; s < 3; s++) {
    const sp = vec(F), pid = person++;
    shoot(2, hall, 15, 30, () => ({ people: [near(sp, 0.05)], widths: [90], subject: pid }));
    scene--;
    t += 60;
  }
  // person truth for faceless scenes = the scene itself
  truth.person = truth.person.map((p, i) => (p >= 0 ? p : 1000 + truth.scene[i]));
  return { items, truth };
}

const corrupt = {
  clean: (it) => it,
  transfer: (it) => it.map((x) => ({ ...x, meta: { ...x.meta, time: T0 + 86400 } })),
  "stripped (all)": (it) => it.map((x) => ({ ...x, meta: null })),
  "stripped (50%)": (it) => it.map((x, i) => ({ ...x, meta: i % 2 ? null : x.meta })),
  "phone clock +1 h": (it) => it.map((x) => ({ ...x, meta: { ...x.meta, time: x.meta.time + (x.meta.camera === "Phone" ? 3600 : 0) } })),
  shuffled: (it) => {
    const ts = it.map((x) => x.meta.time);
    return it.map((x, i) => ({ ...x, meta: { ...x.meta, time: ts[(i * 37 + 11) % ts.length] } }));
  },
};
const ablate = {
  "visual only": (it) => it.map((x) => ({ ...x, meta: null, people: null })),
  "+ time": (it) => it.map((x) => ({ ...x, people: null })),
  "+ time + faces": (it) => it,
};

const { items, truth } = makeDay();
const rows = [];
for (const [cname, c] of Object.entries(corrupt)) {
  for (const [aname, a] of Object.entries(ablate)) {
    if (cname !== "clean" && aname === "visual only") continue; // visual only ignores time anyway
    const it = a(c(items));
    const t0 = performance.now();
    const st = buildStructure(it, Date.UTC(2026, 11, 10) / 1000);
    const ms = performance.now() - t0;
    const n = it.length;
    rows.push({
      condition: cname,
      config: aname,
      time_trusted: st.trust.trusted,
      events_ari: +ari(labels(st.events, n), truth.event).toFixed(3),
      scenes_ari: +ari(labels(st.scenes, n), truth.scene).toFixed(3),
      persons_ari: +ari(labels(st.persons, n), truth.person).toFixed(3),
      n_events: st.events.length,
      n_scenes: st.scenes.length,
      n_persons: st.persons.length,
      ms: +ms.toFixed(1),
    });
  }
}
const truthCounts = { photos: items.length, events: new Set(truth.event).size, scenes: new Set(truth.scene).size, persons: new Set(truth.person).size };
const out = "../results/event_grouping";
mkdirSync(out, { recursive: true });
writeFileSync(`${out}/synthetic_stress.json`, JSON.stringify({ truth: truthCounts, rows }, null, 1));
const md = [
  `# Event grouping: synthetic stress test (D41)`,
  ``,
  `Made-up conference day, ${truthCounts.photos} photos: ${truthCounts.events} events, ${truthCounts.scenes} scenes, ${truthCounts.persons} person groups (4 morning talks + 3 afternoon talks in the same-looking hall, a prize-giving with a constant presenter and 5 recipients, registration, lunch elsewhere; a phone shoots every 4th photo). Features are synthetic, so this checks the logic and the trust check, not real-world accuracy. Regenerate: \`cd app && node scripts/event_stress.mjs\`.`,
  ``,
  `| Condition | Config | Time trusted | Event ARI | Scene ARI | Person ARI | #events / scenes / persons | ms |`,
  `|---|---|---|---|---|---|---|---|`,
  ...rows.map((r) => `| ${r.condition} | ${r.config} | ${r.time_trusted ? "yes" : "no"} | ${r.events_ari} | ${r.scenes_ari} | ${r.persons_ari} | ${r.n_events} / ${r.n_scenes} / ${r.n_persons} | ${r.ms} |`),
  ``,
];
writeFileSync(`${out}/synthetic_stress.md`, md.join("\n"));
console.log(md.join("\n"));

# Event grouping: synthetic stress test (D41)

Made-up conference day, 202 photos: 3 events, 5 scenes, 14 person groups (4 morning talks + 3 afternoon talks in the same-looking hall, a prize-giving with a constant presenter and 5 recipients, registration, lunch elsewhere; a phone shoots every 4th photo). Features are synthetic, so this checks the logic and the trust check, not real-world accuracy. Regenerate: `cd app && node scripts/event_stress.mjs`.

| Condition | Config | Time trusted | Event ARI | Scene ARI | Person ARI | #events / scenes / persons | ms |
|---|---|---|---|---|---|---|---|
| clean | visual only | no | 0 | 0.639 | 0.254 | 1 / 4 / 4 | 84.8 |
| clean | + time | yes | 1 | 1 | 0.472 | 3 / 5 / 5 | 22.5 |
| clean | + time + faces | yes | 1 | 1 | 1 | 3 / 5 / 14 | 18.9 |
| transfer | + time | no | 0 | 0.639 | 0.254 | 1 / 4 / 4 | 76.6 |
| transfer | + time + faces | no | 0 | 0.639 | 1 | 1 / 4 / 14 | 96.9 |
| stripped (all) | + time | no | 0 | 0.639 | 0.254 | 1 / 4 / 4 | 76.8 |
| stripped (all) | + time + faces | no | 0 | 0.639 | 1 | 1 / 4 / 14 | 92.7 |
| stripped (50%) | + time | no | 0 | 0.639 | 0.254 | 1 / 4 / 4 | 92.7 |
| stripped (50%) | + time + faces | no | 0 | 0.639 | 1 | 1 / 4 / 14 | 105.2 |
| phone clock +1 h | + time | yes | 1 | 1 | 0.472 | 3 / 5 / 5 | 17.8 |
| phone clock +1 h | + time + faces | yes | 1 | 1 | 1 | 3 / 5 / 14 | 17 |
| shuffled | + time | no | 0 | 0.639 | 0.254 | 1 / 4 / 4 | 89.9 |
| shuffled | + time + faces | no | 0 | 0.639 | 1 | 1 / 4 / 14 | 100.6 |

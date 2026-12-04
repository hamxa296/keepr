# Keepr: execution plan for Sat 5 Dec 2026 (start 07:00 PKT)

Written Fri 4 Dec 2026 night, for the all-day session. Deadline for the project: 13 Dec. Go/no-go checkpoint: 12 Dec, student val pair accuracy ≥ 0.70.

Where we stand (from `results/results_sheet.csv` and D14):
- Baseline EfficientNet-B0 student: test high-agreement 0.730 ± 0.018, val 0.663 (below the 0.70 target).
- VLM-teacher distillation, seed 0 (`none` weighting): val 0.663, test 0.679. Distillation has not helped yet.
- Seed 1 of distillation was never run with the teacher (teacher CSV not found on Kaggle). It is logged as a baseline rerun, not a distillation run.
- Teacher CSV `qwen7b_train.csv` checked on Fri night: 10,940 rows, one row per train pair, no blanks, no duplicate ids. Column meanings match `src/keepr/teacher.py` (`p_ab` = P(img_a better) with img_a shown first; `p_ba` = the same with img_b shown first). Median seconds per pair 1.8; total about 5.5 GPU-hours of teacher time (already done, not repeated).
- **Position bias in the teacher.** Using the repo's definition (`(p_ab > 0.5) == (p_ba > 0.5)`), only 7.3% of train pairs are order-consistent. The teacher picks whichever photo is shown *second* 96% of the time (mean `p_ab` 0.23, mean `p_ba` 0.77). This matches the 7% gate pass rate on the val probe. Order averaging in `teacher_logit` cancels the bias, but very little content signal is left (mean entropy weight 0.055 in the seed-0 run). This is a likely reason distillation has not helped, not a proven one. It raises the priority of step 9 (CLIP-head teacher).

## Sheet: tasks still open (read Fri night, read-only)

| Sheet task | Owner now | Status now | Who does it |
|---|---|---|---|
| Phone-photo protocol + Label Studio | empty | Not done | B (protocol draft: Claude; consent with friends: human) |
| App: burst grouping + "Best" badge | empty | Not done | C (Claude builds) |
| Face pseudo-labels into `data/face_labels.csv` | empty | Not done | A (Claude builds) |
| Hand-label ~200 face crops into `data/face_check.csv` | empty | Not done | B (human, a few hours) |
| Scorecard + 2 plots | empty | Not done | B (Claude builds) |
| App screenshots + browser speed number | empty | Not done | C (Claude builds) |
| 1-page memo | empty | Not done | A (Claude drafts; supervisor review is human) |
| Friday decision in README | All | Not done | All (decision needs a human call) |
| B and C each rerun one training job | All | Doing | B and C (human, Kaggle) |
| Kaggle starter notebook | qurat | Doing | teammate |
| Read Phototriage terms (data/README.md) | Rabia | Doing | teammate |

Row numbers: the coordinator's list used 22, 30-40. I did not re-check them against the sheet's row index; please confirm before you edit it.

Note on the sheet: the tracker Summary shows 8 Not done, 3 Doing, 25 Done. Per the sync rule, every row we start or finish must be flagged to you with the row and value. Tomorrow's sheet edits are yours.

## Ordered plan

Times are Claude build time (CPU, in this session) plus GPU time and hand steps. GPU = Kaggle T4 ×2 run, about 25-30 min for one EfficientNet-B0 run.

### Block 1: morning checks (07:00-08:00)
0. Pull `main` (or the working branch), confirm `python -m keepr.make_pairs` gives 10,940 train pairs and the teacher report still runs on the CSV. CPU, 20 min. Blocker: the CSV must be in the repo's `teacher/` folder or passed by path.
1. Decide the Kaggle route (see "Needed from hamza"). CPU, 0 min.

### Block 2: distillation reruns (next_steps §1 and §3, the critical path)
2. Distillation seed 1 with the teacher CSV attached. GPU: yes, about 30 min. Build: 0 min (command is in `next_steps.md`). Check: the log must show `teacher=...`, `distill:` before epoch 0, and `distill_loss` each epoch. Blocker: teacher CSV not attached as a Kaggle input (the Mon-Tue failure again).
3. Distillation seed 2, same command. GPU: yes, about 30 min. Can run in parallel with step 2 on the second T4. Blocker: same.
4. Teammate: baseline seed 0 at 4 epochs (no teacher). GPU: yes. Not on our path; leave to the teammate.
5. Compute the 3-seed distillation mean ± std (`none` weighting) and write it into D14. CPU, 15 min.

### Block 3: accuracy work toward val ≥ 0.70 (next_steps §5, in priority order)
Each step is a small code change, a CPU unit test, then one GPU run. Report each change to hamza before running it (next_steps rule).
6. Pair-consistent augmentation: same crop and flip for img_a and img_b (`src/keepr/data.py`). Build 45 min. GPU 30 min.
7. Soft labels (train on `vote_frac`, flag `train.soft_labels=true` already exists). Build 15 min. GPU 30 min.
8. Gentler fine-tuning: backbone lr 1e-5, head lr 1e-4, 2-3 epochs, early blocks frozen. Build 20 min (config only, needs a freeze option, 30 min). GPU 20 min.
9. CLIP-head teacher (0.806 test) cross-fit by series, k=5 folds, to replace the VLM as teacher. Build 90 min. Runs on CPU from `keepr-feats` (minutes), then one GPU distillation run. Given the VLM's position bias (see top), I'd start building this in parallel with 6-8 rather than wait.
10. Input size 288 or 320. Config change, 10 min. GPU 40 min each.
11. Stronger backbone. Not planned for Saturday; only if 6-10 all fail.

Stop rule: if no run reaches val ≥ 0.70 by the end of Block 3, the 12 Dec checkpoint goes to the grey-zone path (report 0.66 with the honest gap, and say so in the memo).

### Block 4: feasibility deliverables (CPU, can run any time, ideally during GPU waits)
12. Scorecard (`docs/planning/feasibility_checklist.md`) with real numbers. Build 40 min. Numbers: val 0.663 grey zone; seed std 0.018 pass; browser 63.2 ms pass; ECE 0.117 pass; student ÷ CLIP 0.99 val / 0.91 test; VLM order-consistent 0.892 with a gate that passes on 7% of pairs.
13. Two plots from existing outputs: `reliability.png` and `risk_coverage.png` from `results/baseline_effb0/<run>/`. Build 20 min.
14. One-page memo draft: GO or grey-zone recommendation with the risks. Build 40 min. Human: A reviews and shows the supervisor.
15. Decision entry in `README.md` under "Feasibility decision". Build 10 min. Human: hamza picks the decision.
16. Face pseudo-labels into `data/face_labels.csv` (sheet row for A). Build 2 h (MediaPipe pose and Laplacian sharpness on 112 px crops, CelebA/CEW heads). GPU: optional. Blocker: occlusion label source is still open.
17. Face check set: about 200 hand-labelled crops (B). Human work of a few hours; Claude cannot do it. Claude can build the labelling sheet and the CSV schema in 20 min.
18. Phone-photo protocol and Label Studio setup (B). Build 30 min for the protocol draft. Consent asks to 5 friends are human.

### Block 5: app (C)
19. Burst grouping (cosine similarity on the embeddings) with a "Best" badge from the real model (`app/`). Build 2 h, plus a local test against the real INT8 model (4.3 MB). The .onnx is not in git under `app/public/`, so the test needs the file from `keepr-checkpoints` or your laptop. CPU only.
20. App screenshots (3) with Playwright at deviceScaleFactor 2, plus the browser speed number (63.2 ms, re-measure after step 19). Build 60 min.

### Block 6: close-out (after the runs)
21. Update `results/results_sheet.csv` with every run and its D-number in `docs/decisions.md`. Build 30 min.
22. Log every failure and surprise in `docs/decisions.md` (RESULTS LOG RULE). Build 20 min.
23. Friday decision recorded (row 40). Human decision. Claude writes it up.

## Needed from hamza before 07:00

1. **Upload `qwen7b_train.csv` to Kaggle as a private dataset**, and attach it to the launcher along with `hamxa296/phototriage-keepr`. The file name must stay `qwen7b_train.csv`. Without it steps 2-3 cannot run. The file is also in the project folder as an upload.
2. **Choose the Kaggle route.** The cloud cannot reach kaggle.com and the Kaggle connector is unauthenticated. Options:
   - (a) Remote Control on your laptop (Kaggle CLI there). The laptop must stay on. I start the runs and read the output.
   - (b) You click "Save & Run All" and paste the output, as in `next_steps.md`.
   Recommendation: (a), so I can run the queue without waiting for you. If the laptop is off, we fall back to (b).
3. **Confirm the lambda for distillation.** The seed 0 `none` run used `lambda=0.5`. The config default is `lambda=1.0`. The command in `next_steps.md` uses 0.5 to match seed 0. Confirm or change it.
4. **Confirm where commits go.** Your standing rule is main, no Claude attribution. The repo's branch rule is `claude/project-thread-q6or32`. I can push this doc to the branch now and you merge it, or I can push to main if you confirm.
5. **Teammates:** B owns the face check hand-labels (row 36), the phone-photo protocol (row 22), and the friends' consent. C owns the burst badge and screenshots. These cannot be done by Claude.
6. **Sheet edits:** you update the Owner and Status cells. I will tell you each row and value as we start or finish it.

## Risks

- Kaggle access is the single biggest blocker. Without step 2 or step 3, the distillation question stays open.
- Val at 0.663 is 0.037 below the 0.70 target. Distillation has not moved it. Block 3 is a gamble, not a sure fix.
- The occlusion label source for face heads is still undecided.
- The teammate baseline seed 0 at 4 epochs is not committed yet. Its numbers may change the seed-0 story in D9.

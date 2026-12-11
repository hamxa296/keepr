# Submission checklist (task 14)

Version 1.0 · 11 Dec 2026 · due **Sun 13 Dec 2026**. Claude prepared this; submitting is done by a team member.

## 1. What goes in the bundle

| # | Item (brief deliverable) | File / link | Ready? |
|---|---|---|---|
| 1 | Technical report, PDF, IEEE, ≤ 12 pages (D7) | `report/keepr_report.pdf` (11 pages) | ⏳ after placeholders are filled (see `docs/report_final_pass.md` §4) |
| 2 | Requirements spec (D1) | report Sec. IV + `docs/requirements.md` | ✅ |
| 3 | Data analysis + baseline notebook (D2) | `docs/dataset_exploration_report.md` (from the Kaggle exploration notebook), `notebooks/kaggle_launcher.ipynb`, `results/baseline_effb0/` | ✅ |
| 4 | Ablation + efficiency notebooks/results (D3) | `results/ablations/summary.csv` (`scripts/ablation_summary.py`), `results/pareto/`, D12 | ✅ |
| 5 | Robustness / calibration / OOD / failures (D4) | `results/stress/`, `results/explain/`, `scripts/stress_test.py`, `scripts/explain.py`, `notebooks/runs/stress/run.ipynb`, `notebooks/runs/explain/run.ipynb` | ✅ |
| 6 | Working prototype + demo (D5) | `app/` (run steps in `app/README.md`), screenshots `docs/figures/app/` | ⏳ record a 2–3 min demo video (see §3) |
| 7 | Model card + trade-offs (D6) | `docs/model_card.md` + report Appendix A, Sec. XII | ✅ |
| 8 | Contribution statement (D8) | report Appendix C | ⏳ members confirm |
| — | AI-use disclosure (brief rule) | report Appendix B | ⏳ team agrees wording |
| — | Reproducibility: seeds, configs, requirements | `configs/`, `requirements.txt` (pinned), `results/repro/README.md`, `notebooks/runs/repro` | ✅ |
| — | Decision log (shows the reasoning behind every choice) | `docs/decisions.md` | ✅ |

## 2. Never include

- Any private photo: wedding bursts, gallery bursts, video clips, face crops of real people outside Phototriage. Only the aggregate JSONs already in `results/bursts_check/` and `results/video_best_frame/`.
- Phototriage images or `pairs.csv` (we don't redistribute the dataset; the script regenerates it).
- Model weights from non-commercial sources (`face_embed.onnx`); `app/scripts/get_face_model.py` fetches it.
- `.env`, Kaggle tokens (`~/.kaggle/access_token`), any credentials.

## 3. Demo (about 2–3 minutes, screen recording)

1. `cd app && npm install && npm run setup-assets && npm run build && npm start` (models in `app/public/models/` must be the final export: `keepr_scorer.json` should name the 20261210 robust run).
2. Open http://localhost:3000, click **Try sample photos**: show a clear **Best** burst and the cat toss-up marked **Not sure** (both kept).
3. Move the strictness slider; show keep/skip and **Download kept** (zip).
4. Drop a folder of your own photos (not the wedding set) with a blink: show "Eyes closed" and that the pick moves to the open-eyes shot.
5. Show the per-stage speed (model ms/photo) and the `/video` page on a short clip.
6. Say once: "everything ran in this browser; nothing was uploaded".

## 4. Final steps (Sun 13 Dec)

1. `git pull` on main; rebuild the PDF; check the page count (≤ 12) and that no red `[...]` text is left.
2. Tag the submitted state: `git tag submission-2026-12-13 && git push origin submission-2026-12-13`, so the examiners see exactly what was submitted.
3. Make sure the repo is visible to the instructor (add as collaborator or share a zip of the tagged commit, whichever the course asks for).
4. Upload: report PDF, repo link or zip, demo video link.
5. Viva: everyone runs through `docs/viva_pack.md` Part C together at least once.

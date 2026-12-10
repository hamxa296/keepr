# Task #3 reproducibility (D29)

Fresh-clone Kaggle kernel `keepr-repro` (notebooks/runs/repro) reran predictions from the 5 Dec locked
checkpoint (EffB0 two-teacher KD s0) and re-evaluated. Compared with results/r3b/20261205_effb0fkd_l14sig_s0
by scripts/repro_check.py: all 16 val/test metrics (acc hi/all, ECE, NLL, Brier, acc@90/80/70) differ by
+0.0000. REPRO OK. requirements.txt is pinned from that kernel's pip freeze.

Issue found: the kernel's final check pointed at eval/metrics.json, but evaluate wrote to
preds/eval_<run>_test/metrics.json, so the in-kernel check crashed; it was run on the laptop on the
kernel's output instead. Fixed in the notebook. Not yet repeated for the 10 Dec final model (D31).

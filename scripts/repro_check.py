"""Compare a re-run's metrics.json against the locked run's (task #3, reproducibility).

Usage: python scripts/repro_check.py NEW_metrics.json [OLD_metrics.json] [--tol 0.005]
Exit code 0 when every shared accuracy/calibration number matches within tol.
"""
import json
import sys

LOCKED = "results/r3b/20261205_effb0fkd_l14sig_s0/eval/metrics.json"
KEYS = ["accuracy_high_agreement", "accuracy_all", "ece", "nll", "brier", "acc@90", "acc@80", "acc@70"]

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("new"); ap.add_argument("old", nargs="?", default=LOCKED)
ap.add_argument("--tol", type=float, default=0.005)
a_ = ap.parse_args(); tol = a_.tol
new, old = json.load(open(a_.new)), json.load(open(a_.old))
bad = 0
print(f"{'split':8} {'metric':26} {'locked':>9} {'rerun':>9} {'diff':>9}")
for split in ("val_raw", "raw"):
    for k in KEYS:
        a, b = old[split].get(k), new[split].get(k)
        if a is None or b is None:
            continue
        d = b - a
        flag = "" if abs(d) <= tol else "  <-- MISMATCH"
        bad += bool(flag)
        print(f"{'val' if split == 'val_raw' else 'test':8} {k:26} {a:9.4f} {b:9.4f} {d:+9.4f}{flag}")
print("REPRO OK" if not bad else f"REPRO FAILED: {bad} numbers differ by more than {tol}")
sys.exit(1 if bad else 0)

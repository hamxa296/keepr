"""Mean ± std over seeds for every run family, plus the student ÷ CLIP ratio (H1).

    python -m keepr.summarize outputs results/baseline_effb0 --out results/feat_heads/summary.csv

Looks for */metrics.json (written by keepr.evaluate) under each folder. A run family is the
run name with its trailing _s<seed> removed. Prints a table of test high-agreement accuracy,
val accuracy, raw and temperature-scaled ECE, and each family's accuracy as a fraction of the
best CLIP family.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def run_name(path: str) -> str:
    """metrics.json lives in <run>/ or <run>/eval/; return <run>."""
    d = os.path.dirname(path)
    return os.path.basename(os.path.dirname(d)) if os.path.basename(d) == "eval" else os.path.basename(d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    rows = []
    for d in args.dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)):
            m = json.load(open(p))
            run = run_name(p)
            rows.append({
                "family": re.sub(r"_s\d+$", "", run), "run": run,
                "test_acc_hi": m["raw"]["accuracy_high_agreement"],
                "test_acc_all": m["raw"]["accuracy_all"],
                "val_acc": m.get("val_raw", {}).get("accuracy_all"),
                "ece_raw": m["raw"]["ece"],
                "ece_scaled": m.get("scaled", {}).get("ece"),
                "T": m.get("temperature"),
            })
    if not rows:
        raise SystemExit("no metrics.json found")
    df = pd.DataFrame(rows)
    cols = ["test_acc_hi", "test_acc_all", "val_acc", "ece_raw", "ece_scaled", "T"]
    g = df.groupby("family")
    summ = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    summ.insert(0, "n_seeds", g.size())
    clip = summ[summ.index.str.contains("clip")]
    if len(clip):
        ref = clip["test_acc_hi_mean"].max()
        summ["ratio_to_best_clip"] = summ["test_acc_hi_mean"] / ref
    summ = summ.sort_values("test_acc_hi_mean", ascending=False)

    def pm(r, c, k=3):
        s = r[f"{c}_std"]
        return f"{r[f'{c}_mean']:.{k}f}" + (f" ± {s:.{k}f}" if np.isfinite(s) else "")
    print(f"{'family':<34}{'seeds':>6}  {'test hi-agree':>16}  {'val acc':>16}  {'ECE raw':>16}  "
          f"{'ECE after T':>16}  {'÷ CLIP':>7}")
    for fam, r in summ.iterrows():
        ratio = f"{r['ratio_to_best_clip']:.3f}" if "ratio_to_best_clip" in r else "-"
        print(f"{fam:<34}{int(r['n_seeds']):>6}  {pm(r, 'test_acc_hi'):>16}  {pm(r, 'val_acc'):>16}  "
              f"{pm(r, 'ece_raw'):>16}  {pm(r, 'ece_scaled'):>16}  {ratio:>7}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        summ.to_csv(args.out)
        df.to_csv(os.path.splitext(args.out)[0] + "_runs.csv", index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

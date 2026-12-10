"""Paired significance of the distilled student vs the baseline (same seed 0, same pairs).

Exact two-sided McNemar test on high-agreement pairs and a paired bootstrap 95% CI of the accuracy
difference (10,000 resamples of pairs; pairs within a series are not independent, so the CI is
somewhat optimistic). Writes results/significance.json. Used in the report, Sec. VI.
"""
import json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

R = Path("results")
RUNS = {
    "baseline_s0": R / "baseline_effb0/20261204_effb0_s0e4/preds/20261204_effb0_s0e4_{}.csv",
    "kd2_s0": R / "r3b/20261205_effb0fkd_l14sig_s0/preds/20261205_effb0fkd_l14sig_s0_{}.csv",
}


def load(split):
    out = None
    for k, pat in RUNS.items():
        d = pd.read_csv(str(pat).format(split))[["pair_id", "p_a", "label", "vote_frac"]]
        d = d.rename(columns={"p_a": k})
        out = d if out is None else out.merge(d[["pair_id", k]], on="pair_id")
    return out[(out.vote_frac > 0.7) | (out.vote_frac < 0.3)]


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


res = {}
rng = np.random.default_rng(0)
for split in ["val", "test"]:
    d = load(split)
    y = (d.vote_frac > 0.5).astype(int).values
    a = ((d.baseline_s0.values > 0.5).astype(int) == y)
    b = ((d.kd2_s0.values > 0.5).astype(int) == y)
    only_kd, only_base = int((b & ~a).sum()), int((a & ~b).sum())
    idx = rng.integers(0, len(y), (10000, len(y)))
    diffs = b[idx].mean(1) - a[idx].mean(1)
    res[split] = dict(n_hi=int(len(y)), acc_baseline=round(a.mean(), 4), acc_kd=round(b.mean(), 4),
                      diff=round(b.mean() - a.mean(), 4), kd_right_base_wrong=only_kd, base_right_kd_wrong=only_base,
                      mcnemar_p=round(mcnemar_exact(only_kd, only_base), 5),
                      ci95=[round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)])
    print(split, res[split])
json.dump(res, open(R / "significance.json", "w"), indent=1)

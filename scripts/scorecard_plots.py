"""Scorecard plots (sheet row 37): reliability diagram and risk-coverage curve
for the EfficientNet-B0 baseline, 3 seeds, Phototriage test pairs.

Inputs are the prediction CSVs written by train.py (pair_id, p_a, label, vote_frac),
shared as the Kaggle dataset keepr-preds. Temperature is fit per seed on that
seed's val predictions (D7), then applied to its test predictions.

    python scripts/scorecard_plots.py --preds-root <dir with <run>/preds/*.csv> \
        --runs 20261129_effb0_s0 20261129_effb0_s1 20261129_effb0_s2 \
        --out results/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from keepr.evaluate import ece, fit_temperature, risk_coverage, sigmoid, to_logit

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#333333"


def find(root: Path, run: str, split: str) -> Path:
    hits = sorted(root.rglob(f"{run}_{split}.csv"))
    if not hits:
        raise FileNotFoundError(f"{run}_{split}.csv not under {root}")
    return hits[0]


def load(root: Path, runs: list[str]):
    out = []
    for r in runs:
        val = pd.read_csv(find(root, r, "val"))
        test = pd.read_csv(find(root, r, "test"))
        t = fit_temperature(val["p_a"].to_numpy(float), val["label"].to_numpy(int))
        p = test["p_a"].to_numpy(float)
        out.append(dict(run=r, T=t, y=test["label"].to_numpy(int), p_raw=p,
                        p_scaled=sigmoid(to_logit(p) / t)))
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(alpha=0.25, lw=0.6)


def plot_reliability(seeds, path, n_bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.concatenate([s["y"] for s in seeds])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    summary = {}
    for ax, key, color, name in [(axes[0], "p_raw", BLUE, "Before temperature scaling"),
                                 (axes[1], "p_scaled", ORANGE, "After temperature scaling")]:
        p = np.concatenate([s[key] for s in seeds])
        e_pooled, tab = ece(p, y, n_bins)
        e_seeds = [ece(s[key], s["y"], 15)[0] for s in seeds]  # 15 bins = metrics.json definition
        t = tab.dropna()
        w = (t["hi"] - t["lo"]).to_numpy()
        ax.bar(t["lo"] + 0.002, t["accuracy"], width=w - 0.004, align="edge", color=color,
               label="accuracy in bin")
        ax.plot(t["confidence"], t["accuracy"], "o", ms=0)  # keeps limits honest
        ax.plot([0.5, 1], [0.5, 1], "--", color=INK, lw=1, label="perfect calibration")
        for lo, hi, n in zip(t["lo"], t["hi"], t["n"]):
            ax.text((lo + hi) / 2, 0.02, str(int(n)), ha="center", va="bottom", fontsize=6, color=INK)
        ax.set(xlim=(0.5, 1), ylim=(0, 1))
        ax.set_xlabel("confidence max(p, 1 − p)", fontsize=8, color=INK)
        ax.set_title(f"{name}\nECE {np.mean(e_seeds):.3f} ± {np.std(e_seeds, ddof=1):.3f} (3 seeds)",
                     fontsize=9, color=INK)
        style(ax)
        summary[key] = dict(ece_mean=float(np.mean(e_seeds)), ece_std=float(np.std(e_seeds, ddof=1)),
                            ece_pooled_10bins=float(e_pooled))
    axes[0].set_ylabel("accuracy", fontsize=8, color=INK)
    axes[0].legend(loc="upper left", fontsize=7, frameon=False)
    fig.suptitle("EfficientNet-B0 baseline, Phototriage test pairs (n = 3 × 483), "
                 "numbers under bars = pairs per bin", fontsize=8, color=INK, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return summary


def plot_risk_coverage(seeds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    curves, stats = [], []
    for s in seeds:
        at, cov, acc = risk_coverage(s["p_scaled"], s["y"])
        curves.append(acc)
        stats.append(at)
        ax.plot(cov, acc, color=BLUE, lw=0.8, alpha=0.35)
    n = min(len(c) for c in curves)
    cov = np.arange(1, n + 1) / n
    mean = np.mean([c[:n] for c in curves], axis=0)
    ax.plot(cov, mean, color=BLUE, lw=2, label="mean of 3 seeds (thin: each seed)")
    a100 = np.mean([s["acc@100"] for s in stats])
    a80 = np.mean([s["acc@80"] for s in stats])
    ax.axhline(a100, color=GREY, lw=1, ls="--", label=f"answer everything: {a100:.3f}")
    ax.axvline(0.8, color=GREY, lw=0.8, ls=":")
    ax.plot([0.8], [a80], "o", ms=8, color=ORANGE, mec="white", mew=2,
            label=f"abstain on 20%: {a80:.3f} (+{100 * (a80 - a100):.1f} pts)")
    ax.set(xlim=(0.05, 1), ylim=(0.5, 1))
    ax.set_xlabel("coverage (share of pairs answered, most confident first)", fontsize=8, color=INK)
    ax.set_ylabel("accuracy on answered pairs", fontsize=8, color=INK)
    ax.set_title("Risk–coverage: EfficientNet-B0 baseline, test, all pairs", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    gains = [s["acc@80"] - s["acc@100"] for s in stats]
    return dict(acc100_mean=float(a100), acc80_mean=float(a80),
                gain80_mean_pts=float(100 * np.mean(gains)), gain80_std_pts=float(100 * np.std(gains, ddof=1)),
                per_seed={sd["run"]: st for sd, st in zip(seeds, stats)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-root", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = load(a.preds_root, a.runs)
    summary = dict(runs=a.runs, temperatures={s["run"]: s["T"] for s in seeds},
                   reliability=plot_reliability(seeds, a.out / "scorecard_reliability.png"),
                   risk_coverage=plot_risk_coverage(seeds, a.out / "scorecard_risk_coverage.png"))
    (a.out / "scorecard_numbers.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Pair accuracy, ECE, reliability diagram, temperature scaling, risk-coverage.

    python -m keepr.evaluate --pred outputs/<run>/preds/<run>_test.csv \
        --val outputs/<run>/preds/<run>_val.csv --out results/runs/<run>

Input CSVs follow the preds contract (pair_id, p_a, label, vote_frac). With --val, a temperature T
is fitted on val (minimum NLL) and the test metrics are reported before and after scaling.
Writes metrics.json, reliability.png, p_vs_vote.png and risk_coverage.png to --out.

Conventions (decisions.md D7):
  * accuracy_high_agreement is the official Phototriage protocol (test.m): pairs whose
    vote_frac > 0.7 or < 0.3, scored on the majority side. This is the headline number.
  * ECE is binary-confidence ECE: confidence = max(p, 1 - p), correct = (p > 0.5) == label,
    15 equal-width bins on [0.5, 1]. It is symmetric in which photo is called "A".
  * Risk-coverage keeps the most confident pairs first; we report accuracy at 100/90/80/70%.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr

EPS = 1e-7


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def nll(p, y) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, n_bins: int = 15) -> tuple[float, pd.DataFrame]:
    conf = np.maximum(p, 1 - p)
    correct = ((p > 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows, total = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            total += m.mean() * gap
            rows.append((edges[b], edges[b + 1], int(m.sum()), conf[m].mean(), correct[m].mean()))
        else:
            rows.append((edges[b], edges[b + 1], 0, np.nan, np.nan))
    return float(total), pd.DataFrame(rows, columns=["lo", "hi", "n", "confidence", "accuracy"])


def risk_coverage(p, y, coverages=(1.0, 0.9, 0.8, 0.7)) -> tuple[dict, np.ndarray, np.ndarray]:
    conf = np.maximum(p, 1 - p)
    correct = ((p > 0.5).astype(int) == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    cov = np.arange(1, len(y) + 1) / len(y)
    at = {f"acc@{int(c * 100)}": float(cum_acc[max(int(np.ceil(c * len(y))) - 1, 0)]) for c in coverages}
    at["aurc"] = float(np.mean(1 - cum_acc))  # area under the risk-coverage curve, lower is better
    return at, cov, cum_acc


def fit_temperature(p_val, y_val) -> float:
    z = to_logit(p_val)
    res = minimize_scalar(lambda logt: nll(sigmoid(z / np.exp(logt)), y_val), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def macro_f1_recall(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Macro F1 and macro recall over the two pair classes (A better / B better), see docs/requirements.md."""
    f1s, recs = [], []
    for c in (0, 1):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        recs.append(rec)
    return float(np.mean(f1s)), float(np.mean(recs))


def metrics(df: pd.DataFrame, n_bins: int = 15, agreement: float = 0.7) -> dict:
    p, y = df["p_a"].to_numpy(float), df["label"].to_numpy(int)
    v = df["vote_frac"].to_numpy(float)
    pred = (p > 0.5).astype(int)
    hi = (v > agreement) | (v < 1 - agreement)
    e, _ = ece(p, y, n_bins)
    rc, _, _ = risk_coverage(p, y)
    out = {
        "n_pairs": int(len(df)),
        "n_high_agreement": int(hi.sum()),
        "accuracy_high_agreement": float((pred[hi] == y[hi]).mean()) if hi.any() else None,
        "accuracy_all": float((pred == y).mean()),
        "macro_f1_all": macro_f1_recall(pred, y)[0],
        "macro_recall_all": macro_f1_recall(pred, y)[1],
        "macro_f1_high_agreement": macro_f1_recall(pred[hi], y[hi])[0] if hi.any() else None,
        "macro_recall_high_agreement": macro_f1_recall(pred[hi], y[hi])[1] if hi.any() else None,
        "ece": e,
        "nll": nll(p, y),
        "brier": float(np.mean((p - y) ** 2)),
        **rc,
    }
    if len(df) > 2 and np.std(p) > 0:
        out["pearson_p_vs_vote"] = float(pearsonr(p, v)[0])
        out["spearman_p_vs_vote"] = float(spearmanr(p, v)[0])
    return out


def plot_reliability(p, y, path, n_bins=15, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e, tab = ece(p, y, n_bins)
    t = tab.dropna()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    w = (t["hi"] - t["lo"]).to_numpy()
    ax.bar(t["lo"], t["accuracy"], width=w, align="edge", edgecolor="black", alpha=0.75, label="accuracy")
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="perfect calibration")
    ax.set(xlim=(0.5, 1), ylim=(0, 1), xlabel="confidence max(p, 1-p)", ylabel="accuracy",
           title=f"{title} ECE={e:.3f}".strip())
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_p_vs_vote(p, v, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r, rho = pearsonr(p, v)[0], spearmanr(p, v)[0]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(v, p, s=8, alpha=0.4, edgecolors="none")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="p = vote fraction")
    ax.axhline(0.5, color="grey", lw=0.5)
    ax.axvline(0.5, color="grey", lw=0.5)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="vote fraction for A", ylabel="model P(A preferred)",
           title=f"{title} r={r:.2f}, rho={rho:.2f}".strip())
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_risk_coverage(curves: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for name, (cov, acc) in curves.items():
        ax.plot(cov, acc, label=name)
    ax.set(xlabel="coverage (most confident first)", ylabel="accuracy", xlim=(0, 1))
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="predictions to evaluate (usually test)")
    ap.add_argument("--val", help="validation predictions, to fit temperature T")
    ap.add_argument("--out", help="folder for metrics.json and plots (default: next to --pred)")
    ap.add_argument("--bins", type=int, default=15)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.pred)
    name = os.path.splitext(os.path.basename(args.pred))[0]
    out_dir = args.out or os.path.join(os.path.dirname(args.pred) or ".", f"eval_{name}")
    os.makedirs(out_dir, exist_ok=True)

    res = {"pred_file": args.pred, "raw": metrics(df, args.bins)}
    p, y = df["p_a"].to_numpy(float), df["label"].to_numpy(int)
    _, cov, acc = risk_coverage(p, y)
    curves = {"raw": (cov, acc)}
    plot_reliability(p, y, os.path.join(out_dir, "reliability.png"), args.bins, "raw")
    plot_p_vs_vote(p, df["vote_frac"].to_numpy(float), os.path.join(out_dir, "p_vs_vote.png"), "raw")

    if args.val:
        vdf = pd.read_csv(args.val)
        T = fit_temperature(vdf["p_a"].to_numpy(float), vdf["label"].to_numpy(int))
        sdf = df.copy()
        sdf["p_a"] = sigmoid(to_logit(p) / T)
        res["temperature"] = T
        res["val_raw"] = metrics(vdf, args.bins)
        res["scaled"] = metrics(sdf, args.bins)
        _, cov, acc = risk_coverage(sdf["p_a"].to_numpy(), y)
        curves[f"T={T:.2f}"] = (cov, acc)
        plot_reliability(sdf["p_a"].to_numpy(), y, os.path.join(out_dir, "reliability_scaled.png"),
                         args.bins, f"T={T:.2f}")
    plot_risk_coverage(curves, os.path.join(out_dir, "risk_coverage.png"))

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    keys = ["accuracy_high_agreement", "accuracy_all", "ece", "nll", "brier", "acc@100", "acc@90",
            "acc@80", "acc@70", "aurc", "pearson_p_vs_vote"]
    cols = [c for c in ("raw", "scaled") if c in res]
    print(f"{name}: {res['raw']['n_pairs']} pairs, {res['raw']['n_high_agreement']} high-agreement"
          + (f", T={res['temperature']:.3f} (fit on val)" if "temperature" in res else ""))
    for k in keys:
        vals = [res[c].get(k) for c in cols]
        print(f"  {k:<24}" + "".join(f"{x:>10.4f}" if x is not None else f"{'-':>10}" for x in vals))
    print(f"  {'':<24}" + "".join(f"{c:>10}" for c in cols))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

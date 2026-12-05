"""CLIP-head teacher for distillation (execution plan 5 Dec, step 9; D16).

    python -m keepr.clip_teacher --config configs/clip_vitb16_head.yaml --feats-dir <keepr-feats> \
        --out teacher/clipb16_train.csv --folds 5 --seeds 0 1 2

The frozen CLIP ViT-B/16 + MLP head (D13, 0.806 test hi-agree) as a teacher for the EffB0 student.
A teacher trained on all train pairs would score pairs it was fitted on, so its train-pair labels
would just echo the human labels. Instead the train pairs are cross-fitted: the train series are
split into k folds, and each fold's pairs are scored by heads trained on the other k-1 folds
(several seeds, logits averaged). The best epoch is picked on the val split, as in feat_head.

The output follows the teacher contract (`pair_id, p_ab, p_ba, seconds, mass_ab, mass_ba`) so
`train.distill` reads it unchanged. A feature head has no presentation order, so p_ab = p_ba =
sigmoid(z / T), with T fitted on the out-of-fold logits against vote_frac; the distillation
config then uses temperature 1.0. A report on the out-of-fold labels is printed and saved next to
the CSV (`<out>.report.txt`).
"""
from __future__ import annotations

import argparse
import copy
import os
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from keepr.feat_head import FeatScorer, find_feats, load_config, load_feats, load_pairs, logits_for, pair_rows, train_one
from keepr.teacher import fit_temperature, teacher_confidence


def series_folds(series: pd.Series, k: int, seed: int = 0) -> np.ndarray:
    """Fold id per pair, whole series per fold (no series in two folds)."""
    uniq = np.sort(series.unique())
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % k))
    return series.map(fold_of).to_numpy()


def report(df: pd.DataFrame, z: np.ndarray, temp: float) -> str:
    y = df.label.to_numpy().astype(bool)
    v = df.vote_frac.to_numpy()
    hi = (v >= 0.7) | (v <= 0.3)
    p = 1 / (1 + np.exp(-z / temp))
    w = teacher_confidence(p)
    lines = [
        f"pairs {len(df)}  (high-agreement {int(hi.sum())})",
        f"out-of-fold accuracy, all pairs     {((z > 0) == y).mean():.4f}",
        f"out-of-fold accuracy, high-agree    {((z > 0) == y)[hi].mean():.4f}",
        f"correlation with vote_frac          {np.corrcoef(p, v)[0, 1]:.4f}",
        f"temperature fit to vote_frac        {temp:.3f}",
        f"mean |p - 0.5|                      {np.abs(p - 0.5).mean():.4f}",
        f"mean entropy weight w               {w.mean():.4f}  (Qwen 7B: 0.055)",
        f"pairs with w >= 0.2                 {(w >= 0.2).mean():.3f}",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--feats-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    d = cfg["data"]
    npy = find_feats(args.feats_dir, os.path.basename(d["feats"]))
    feats, row_of = load_feats(npy, find_feats(args.feats_dir, os.path.basename(d["feats_index"])))
    if d.get("l2_normalize", False):
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8

    tr = load_pairs(d["pairs_csv"], "train")
    va = load_pairs(d["pairs_csv"], "val")
    ia, ib = pair_rows(tr, row_of)
    va_a, va_b = pair_rows(va, row_of)
    fold = series_folds(tr.series_id, args.folds)
    z = np.zeros(len(tr))
    tmp = tempfile.mkdtemp(prefix="clip_teacher_")
    t0 = time.time()
    for k in range(args.folds):
        fit, held = fold != k, fold == k
        imgs = np.unique(np.concatenate([ia[fit], ib[fit]]))
        mean, std = feats[imgs].mean(0), feats[imgs].std(0) + 1e-6  # fitting folds' images only
        X = torch.from_numpy((feats - mean) / std)
        splits = {"train": (tr[fit].reset_index(drop=True), ia[fit], ib[fit]), "val": (va, va_a, va_b),
                  "test": (va.iloc[:0], va_a[:0], va_b[:0]), "mean": mean, "std": std}
        zk = []
        for seed in args.seeds:
            c = copy.deepcopy(cfg)
            c["seed"] = seed
            res = train_one(c, X, splits, os.path.join(tmp, f"fold{k}_s{seed}"))
            model = torch.load(os.path.join(tmp, f"fold{k}_s{seed}", "head.pt"), weights_only=False)
            m = cfg["model"]
            net = FeatScorer(X.shape[1], m.get("head", "mlp"), m.get("head_hidden", 256), m.get("dropout", 0.2))
            net.load_state_dict(model["model"])
            zk.append(logits_for(net, X, ia[held], ib[held]))
            print(f"fold {k} seed {seed}: best epoch {res['best_epoch']}, val_acc {res['val_acc']:.4f}, "
                  f"held-out acc {((zk[-1] > 0) == tr.label[held].to_numpy().astype(bool)).mean():.4f}", flush=True)
        z[held] = np.mean(zk, axis=0)
    p_raw = 1 / (1 + np.exp(-z))
    temp = fit_temperature(p_raw, p_raw, tr.vote_frac.to_numpy())
    p = 1 / (1 + np.exp(-z / temp))
    out = pd.DataFrame({"pair_id": tr.pair_id, "p_ab": p.round(6), "p_ba": p.round(6), "seconds": 0.0,
                        "mass_ab": 1.0, "mass_ba": 1.0})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    rep = report(tr, z, temp) + f"\nfolds {args.folds}, seeds {args.seeds}, {time.time() - t0:.0f}s, feats {npy}"
    open(args.out + ".report.txt", "w").write(rep + "\n")
    print(rep, flush=True)
    print(f"wrote {args.out} ({len(out)} rows); use train.distill.temperature=1.0", flush=True)


if __name__ == "__main__":
    main()

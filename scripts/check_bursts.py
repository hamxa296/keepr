"""Check the /bursts grouping (app/lib/bursts.ts, D18) on real Phototriage series.

    python scripts/check_bursts.py --pairs data/processed/pairs.csv --image-root $DATA \
        --model app/public/models/keepr_scorer_int8_weights.onnx --out results/bursts_check

Phototriage series are real bursts / near-duplicate sets shot by one person, so a series is a
ground-truth group. A "camera roll" is simulated by pooling the photos of K series; the app's
grouping (blend of embed cosine and 8x8 colour-layout cosine, average linkage, stop below the
threshold) is run on it and scored with the adjusted Rand index (ARI) against series membership.
Two kinds of roll: K random val series, and K consecutive series ids (neighbouring series are
often from the same trip, so this is the harder, more realistic case). Val split only.
Writes grid.csv (weight x threshold x roll kind: mean ARI, mean groups found vs true) and prints it.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(img: Image.Image, size=224) -> np.ndarray:
    """Resize(224) short side + CenterCrop(224), ImageNet norm: what the app feeds the scorer."""
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    x = (np.asarray(img.crop((l, t, l + size, t + size)), np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)


def layout(img: Image.Image) -> np.ndarray:
    """8x8 colour layout, per-channel standardised, L2-normalised (colourLayout in bursts.ts)."""
    a = np.asarray(img.resize((8, 8), Image.BOX), np.float32).reshape(-1, 3)
    a = (a - a.mean(0)) / (a.std(0) + 1e-6)
    v = a.reshape(-1)
    return v / (np.linalg.norm(v) or 1)


def group(S: np.ndarray, threshold: float) -> np.ndarray:
    """Average linkage on distance 1 - S, cut where the closest groups' mean similarity < threshold."""
    if len(S) == 1:
        return np.ones(1, int)
    D = np.clip(1 - S, 0, None)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=1 - threshold + 1e-9, criterion="distance")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/processed/pairs.csv")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/bursts_check")
    ap.add_argument("--k", type=int, default=8, help="series per simulated camera roll")
    ap.add_argument("--rolls", type=int, default=200)
    a = ap.parse_args()

    p = pd.read_csv(a.pairs, dtype={"series_id": str})
    p = p[p.split == "val"]
    imgs = pd.concat([p[["series_id", "img_a"]].rename(columns={"img_a": "img"}),
                      p[["series_id", "img_b"]].rename(columns={"img_b": "img"})]).drop_duplicates("img")
    imgs = imgs.sort_values(["series_id", "img"]).reset_index(drop=True)
    sess = ort.InferenceSession(a.model)
    emb, lay = [], []
    for i in range(0, len(imgs), 32):
        batch = [Image.open(os.path.join(a.image_root, f)).convert("RGB") for f in imgs.img[i:i + 32]]
        out = sess.run(["embed"], {"input": np.stack([preprocess(b) for b in batch])})[0]
        emb.append(out / np.linalg.norm(out, axis=1, keepdims=True))
        lay += [layout(b) for b in batch]
    E, L = np.concatenate(emb), np.stack(lay)
    SE, SL = E @ E.T, L @ L.T
    series = imgs.series_id.to_numpy()
    uniq = np.unique(series)
    print(f"val: {len(imgs)} photos in {len(uniq)} series (median {int(np.median(pd.Series(series).value_counts()))} per series)")

    # Within- vs between-series similarity, to see where a threshold could sit.
    same = series[:, None] == series[None, :]
    off = ~np.eye(len(series), dtype=bool)
    rows = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        S = w * SE + (1 - w) * SL
        rows.append({"weight": w, "same_mean": S[same & off].mean(), "same_p10": np.quantile(S[same & off], 0.1),
                     "diff_mean": S[~same].mean(), "diff_p90": np.quantile(S[~same], 0.9)})
    sims = pd.DataFrame(rows)
    print(sims.round(3).to_string(index=False))

    rng = np.random.default_rng(0)
    rolls = {"random": [rng.choice(uniq, a.k, replace=False) for _ in range(a.rolls)],
             "consecutive": [uniq[s:s + a.k] for s in rng.integers(0, len(uniq) - a.k, a.rolls)]}
    res = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        S = w * SE + (1 - w) * SL
        for kind, rr in rolls.items():
            for t in np.round(np.arange(0.3, 0.81, 0.05), 2):
                ari, ng, nt = [], [], []
                for r in rr:
                    idx = np.flatnonzero(np.isin(series, r))
                    lab = group(S[np.ix_(idx, idx)], t)
                    ari.append(adjusted_rand_score(series[idx], lab))
                    ng.append(len(np.unique(lab)))
                    nt.append(len(r))
                res.append({"weight": w, "roll": kind, "threshold": t, "ari": np.mean(ari),
                            "ari_sd": np.std(ari), "groups": np.mean(ng), "true_groups": np.mean(nt)})
    grid = pd.DataFrame(res)
    os.makedirs(a.out, exist_ok=True)
    grid.round(4).to_csv(os.path.join(a.out, "grid.csv"), index=False)
    sims.round(4).to_csv(os.path.join(a.out, "similarity.csv"), index=False)
    for kind in rolls:
        g = grid[grid.roll == kind]
        print(f"\n{kind} rolls of {a.k} series: mean ARI (rows weight, cols threshold)")
        print(g.pivot(index="weight", columns="threshold", values="ari").round(3).to_string())
        best = g.loc[g.ari.idxmax()]
        print(f"best: weight {best.weight}, threshold {best.threshold}, ARI {best.ari:.3f}, "
              f"{best.groups:.1f} groups for {best.true_groups:.0f} series")
        cur = g[(g.weight == 0.5) & (g.threshold == 0.5)].iloc[0]
        print(f"app default (0.5, 0.5): ARI {cur.ari:.3f}, {cur.groups:.1f} groups for {cur.true_groups:.0f} series")


if __name__ == "__main__":
    main()

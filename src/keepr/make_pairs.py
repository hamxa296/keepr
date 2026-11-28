"""Build data/processed/pairs.csv from the raw Phototriage release (docs/file_contracts.md).

    python -m keepr.make_pairs --root /kaggle/input/phototriage-keepr --out data/processed/pairs.csv

Phototriage's official test split has no public labels (it was scored by a benchmark server
that is no longer reliable), so:
  * official val series (195 series)        -> our `test`  (the standard labelled benchmark)
  * --val-frac of official train series     -> our `val`   (model selection, temperature fitting)
  * remaining official train series         -> our `train`
Splits are by series, never by photo. The split is a pure function of the seed, so every
teammate who runs this gets the same file.

vote_frac is Phototriage's preference ratio for photo 1 over photo 2 (Bradley-Terry fit over
all raters, the value test.m thresholds at 0.7). If the raw reviews folder is present we also
count how many raters saw each pair (n_votes). We do NOT derive a direction from the reviews:
their LEFT/RIGHT field does not match the compareID order (correlation with vote_frac ~ 0 when
we tried, 28 Nov 2026), so the on-screen order is unknown.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

COLS = ["series_id", "p1", "p2", "pref", "rank1", "rank2"]


def find_one(root: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not hits:
        raise SystemExit(f"no {pattern} under {root}")
    return hits[0]


def raw_votes(reviews_dir: str | None) -> dict:
    """(series, i, j) with i < j -> [votes for i, votes for j], from reviews_trainval/*.json."""
    votes = defaultdict(lambda: [0, 0])
    if not reviews_dir:
        return votes
    for path in glob.glob(os.path.join(reviews_dir, "*.json")):
        sid = int(os.path.basename(path).split(".")[0])
        with open(path, encoding="utf-8") as f:
            for r in json.load(f).get("reviews", []):
                a, b = r["compareID1"] + 1, r["compareID2"] + 1  # ids are 0-based, files 1-based
                winner = a if r.get("userChoice") == "LEFT" else b if r.get("userChoice") == "RIGHT" else None
                if winner is None or a == b:
                    continue
                i, j = min(a, b), max(a, b)
                votes[(sid, i, j)][0 if winner == i else 1] += 1
    return votes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding the Phototriage release")
    ap.add_argument("--out", default="data/processed/pairs.csv")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agreement", type=float, default=0.7)
    args = ap.parse_args(argv)

    train_txt = find_one(args.root, "train_pairlist.txt")
    val_txt = find_one(args.root, "val_pairlist.txt")
    img_dir = os.path.dirname(find_one(args.root, "000001-01.JPG"))
    img_rel = os.path.relpath(img_dir, args.root).replace(os.sep, "/")
    reviews = sorted(glob.glob(os.path.join(args.root, "**", "000001.json"), recursive=True))
    votes = raw_votes(os.path.dirname(reviews[0]) if reviews else None)

    tr = pd.read_csv(train_txt, sep=r"\s+", header=None, names=COLS)
    va = pd.read_csv(val_txt, sep=r"\s+", header=None, names=COLS)
    rng = np.random.default_rng(args.seed)
    series = np.sort(tr["series_id"].unique())
    held = set(rng.choice(series, size=round(len(series) * args.val_frac), replace=False).tolist())
    tr["split"] = np.where(tr["series_id"].isin(held), "val", "train")
    va["split"] = "test"
    df = pd.concat([tr, va], ignore_index=True)

    name = lambda s, k: f"{img_rel}/{s:06d}-{k:02d}.JPG"
    out = pd.DataFrame({
        "pair_id": [f"{s:06d}_{a:02d}_{b:02d}" for s, a, b in zip(df.series_id, df.p1, df.p2)],
        "series_id": df.series_id.map(lambda s: f"{s:06d}"),
        "img_a": [name(s, a) for s, a in zip(df.series_id, df.p1)],
        "img_b": [name(s, b) for s, b in zip(df.series_id, df.p2)],
        "label": (df.pref > 0.5).astype(int),
        "vote_frac": df.pref,
        "split": df.split,
    })
    v = [votes.get((s, min(a, b), max(a, b)), [0, 0]) for s, a, b in zip(df.series_id, df.p1, df.p2)]
    out["n_votes"] = [sum(x) for x in v] if votes else np.nan
    out["high_agreement"] = (out.vote_frac > args.agreement) | (out.vote_frac < 1 - args.agreement)

    missing = [p for p in out.img_a.head(50).tolist() if not os.path.exists(os.path.join(args.root, p))]
    if missing:
        raise SystemExit(f"image paths do not resolve, e.g. {missing[0]}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"wrote {args.out}: {len(out)} pairs, image paths relative to {args.root} ({img_rel}/)")
    print(out.groupby("split").agg(pairs=("pair_id", "size"), series=("series_id", "nunique"),
                                   high_agreement=("high_agreement", "sum"),
                                   label_mean=("label", "mean")).to_string())
    print(f"ties (vote_frac == 0.5): {(out.vote_frac == 0.5).sum()}  pairs with n_votes: {(out.n_votes > 0).mean():.0%}")


if __name__ == "__main__":
    main()

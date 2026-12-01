"""Pairwise head on cached frozen features (rows 27 and 28 of the feasibility tracker).

    python -m keepr.feat_head --config configs/clip_vitb16_head.yaml --feats-dir /kaggle/input/keepr-feats \
        --set run_name=20261201_clipb16head_mlp model.head=mlp --seeds 0 1 2

No images and no GPU: every photo is already a feature vector in feats/<backbone>.npy (D8), so a
run takes seconds to a few minutes on CPU. The model is the same Bradley-Terry setup as the
fine-tuned baseline (D5): a per-photo score s = head(f) and P(A preferred) = sigmoid(sA - sB).

Heads:
  linear  s = w.f + b          (equivalent to logistic regression on fA - fB)
  mlp     s = Linear(GELU(Linear(f)))   one hidden layer, dropout

Features are optionally L2-normalised (CLIP's native cosine space), then standardised with the
mean/std of the training images only. The best epoch is chosen by val pair accuracy, like the
baseline. For each seed, writes <output_dir>/<run_name>_s<seed>/ with config.yaml, log.csv,
head.pt and preds/<run>_val.csv, preds/<run>_test.csv (docs/file_contracts.md), ready for
`python -m keepr.evaluate`.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch import nn

# Kept free of timm/torchvision imports (keepr.train, keepr.data) so it runs on a bare CPU laptop.


def load_config(path: str, overrides: list[str]) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pairs(pairs_csv: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(pairs_csv, dtype={"pair_id": str, "series_id": str})
    return df[df["split"] == split].reset_index(drop=True)


def write_preds(df: pd.DataFrame, logits: np.ndarray, path: str) -> float:
    """preds contract (docs/file_contracts.md): pair_id, p_a, label, vote_frac."""
    out = df[["pair_id"]].copy()
    out["p_a"] = 1 / (1 + np.exp(-logits))
    out["label"], out["vote_frac"] = df["label"].values, df["vote_frac"].values
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    return float(((out["p_a"] > 0.5).astype(int) == out["label"]).mean())


class FeatScorer(nn.Module):
    def __init__(self, dim: int, head: str = "mlp", hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        if head == "linear":
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        elif head == "mlp":
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))
        else:
            raise SystemExit(f"unknown head {head}")

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net(f).squeeze(-1)


def find_feats(feats_dir: str, name: str) -> str:
    """feats_dir may be the folder itself or any parent (Kaggle mounts datasets at varying depth)."""
    if os.path.exists(os.path.join(feats_dir, name)):
        return os.path.join(feats_dir, name)
    hits = sorted(glob.glob(os.path.join(feats_dir, "**", name), recursive=True))
    if not hits:
        raise SystemExit(f"{name} not found under {feats_dir}")
    return hits[0]


def load_feats(npy: str, index_csv: str) -> tuple[np.ndarray, dict]:
    feats = np.load(npy).astype(np.float32)
    idx = pd.read_csv(index_csv)
    if len(idx) != len(feats):
        raise SystemExit(f"{index_csv} has {len(idx)} rows but {npy} has {len(feats)}")
    return feats, dict(zip(idx.img_path, idx.row))


def pair_rows(df: pd.DataFrame, row_of: dict) -> tuple[np.ndarray, np.ndarray]:
    missing = sorted((set(df.img_a) | set(df.img_b)) - set(row_of))
    if missing:
        raise SystemExit(f"{len(missing)} images in pairs.csv have no cached feature, e.g. {missing[0]}; "
                         "was the cache built from a different pairs.csv?")
    return df.img_a.map(row_of).to_numpy(np.int64, copy=True), df.img_b.map(row_of).to_numpy(np.int64, copy=True)


@torch.no_grad()
def logits_for(model, X, ia, ib) -> np.ndarray:
    model.eval()
    s = model(X)
    return (s[ia] - s[ib]).numpy()


def train_one(cfg: dict, X: torch.Tensor, splits: dict, out_dir: str) -> dict:
    t, m = cfg["train"], cfg["model"]
    seed_everything(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    model = FeatScorer(X.shape[1], m.get("head", "mlp"), m.get("head_hidden", 256), m.get("dropout", 0.2))
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 1e-2)))
    tr_df, ia, ib = splits["train"]
    y = torch.tensor(tr_df.label.to_numpy(), dtype=torch.float32)
    v = torch.tensor(tr_df.vote_frac.to_numpy(), dtype=torch.float32)
    ia_t, ib_t = torch.from_numpy(ia), torch.from_numpy(ib)
    bs, n = t["batch_size"], len(tr_df)
    steps = t["epochs"] * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(t["lr"]), total_steps=steps,
                                                pct_start=t.get("warmup_frac", 0.05))
    g = torch.Generator().manual_seed(cfg["seed"])
    soft = t.get("soft_labels", False)
    val_df, va, vb = splits["val"]

    best_acc, best_state, best_epoch, rows = -1.0, None, -1, []
    for epoch in range(t["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for b in torch.randperm(n, generator=g).split(bs):
            s = model(torch.cat([X[ia_t[b]], X[ib_t[b]]]))  # one pass for A and B, like D5
            sa, sb = s.chunk(2)
            logit = sa - sb
            loss = F.binary_cross_entropy_with_logits(logit, v[b] if soft else y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        lv = logits_for(model, X, va, vb)
        val_acc = float(((lv > 0) == val_df.label.to_numpy().astype(bool)).mean())
        val_loss = F.binary_cross_entropy_with_logits(
            torch.tensor(lv), torch.tensor(val_df.label.to_numpy(), dtype=torch.float32)).item()
        rows.append([epoch, tot / n, val_loss, val_acc, round(time.time() - t0, 2)])
        if val_acc > best_acc:
            best_acc, best_epoch, best_state = val_acc, epoch, copy.deepcopy(model.state_dict())

    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "seconds"])
        w.writerows(rows)
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "epoch": best_epoch, "val_acc": best_acc, "cfg": cfg,
                "mean": splits["mean"], "std": splits["std"]}, os.path.join(out_dir, "head.pt"))

    run = os.path.basename(out_dir)
    res = {"run": run, "best_epoch": best_epoch, "n_params": sum(p.numel() for p in model.parameters())}
    for split in ("val", "test"):
        df, a, b = splits[split]
        if len(df):
            res[f"{split}_acc"] = write_preds(df, logits_for(model, X, a, b), os.path.join(out_dir, "preds", f"{run}_{split}.csv"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like model.head=linear")
    ap.add_argument("--feats-dir", help="folder (or any parent) holding the .npy and _index.csv; "
                                        "default: the paths in the config")
    ap.add_argument("--seeds", nargs="*", type=int, help="default: the config's seed")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    d = cfg["data"]

    npy, index_csv = d["feats"], d["feats_index"]
    if args.feats_dir:
        npy = find_feats(args.feats_dir, os.path.basename(npy))
        index_csv = find_feats(args.feats_dir, os.path.basename(index_csv))
    feats, row_of = load_feats(npy, index_csv)

    splits = {s: load_pairs(d["pairs_csv"], s) for s in ("train", "val", "test")}
    splits = {s: (df, *pair_rows(df, row_of)) for s, df in splits.items()}

    if d.get("l2_normalize", False):
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
    tr_imgs = np.unique(np.concatenate(splits["train"][1:]))
    mean, std = feats[tr_imgs].mean(0), feats[tr_imgs].std(0) + 1e-6  # train images only, no leakage
    X = torch.from_numpy((feats - mean) / std)
    splits["mean"], splits["std"] = mean, std

    out_root = cfg.get("output_dir", "outputs")
    print(f"{cfg['run_name']}: feats {feats.shape} from {npy}, head={cfg['model'].get('head')}, "
          f"pairs train={len(splits['train'][0])} val={len(splits['val'][0])} test={len(splits['test'][0])}",
          flush=True)
    for seed in args.seeds if args.seeds else [cfg.get("seed", 0)]:
        c = copy.deepcopy(cfg)
        c["seed"] = seed
        t0 = time.time()
        res = train_one(c, X, splits, os.path.join(out_root, f"{cfg['run_name']}_s{seed}"))
        print(f"  seed {seed}: best epoch {res['best_epoch']}, val_acc {res['val_acc']:.4f}, "
              f"test_acc(all) {res.get('test_acc', float('nan')):.4f}, {res['n_params']} params, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

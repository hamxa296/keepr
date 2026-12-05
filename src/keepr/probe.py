"""Teacher probe (D25 step 1): which frozen backbone, or pair of backbones, ranks Phototriage best?

    # GPU: cache features (each image as shown + horizontally flipped) for several backbones
    python -m keepr.probe extract --root $DATA --out /kaggle/working/probe_feats \
        --backbones clip_l14 siglip2_b16 dinov2_l14
    # CPU or GPU: Bradley-Terry heads on every cached set, plus concatenations, TTA and series context
    python -m keepr.probe heads --feats /kaggle/working/probe_feats --out /kaggle/working/probe

Why: every EfficientNet run sits at val hi-agree 0.70-0.75 while frozen CLIP ViT-B/16 + MLP gets
0.806 on test (D13). Before distilling a teacher into the student we need to know which teacher is
best for *this* task, whether two teachers together beat one (the multi-teacher idea), and how
small CLIP-pretrained encoders (MobileCLIP2-S0, TinyCLIP-8M) do with no fine-tuning at all.

extract writes <out>/<name>.npy (float16, n_images x dim), <name>_flip.npy and <name>_index.csv.
heads writes <out>/runs.csv (one row per set x variant x head x seed) and <out>/summary.csv
(mean +- std over seeds), sorted by val high-agreement accuracy. Selection of the best epoch uses
val accuracy on all pairs, the same rule as train.py and feat_head.py (D22 note).

Variants (all label-free at test time, so they are fair):
  base   features of the image as shown
  tta    train on a random choice of {as shown, flipped} per image per step; score = mean of both
  ctx    features concatenated with (feature - mean feature of the image's series): the burst is
         known in the app, so a score relative to the burst is available at inference
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)

# name -> (loader, arg, image size). Params are the image encoder only.
BACKBONES = {
    "effb0":          ("timm", "efficientnet_b0.ra_in1k", 224),        # 5.3M, our student, ImageNet
    "mobileclip2_s0": ("open_clip", ("MobileCLIP2-S0", "dfndr2b"), 256),  # 11.4M
    "tinyclip_8m":    ("hf_clip", "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M", 224),  # 8M
    "clip_b16":       ("open_clip", ("ViT-B-16", "openai"), 224),      # 86M, the D13 reference
    "clip_l14":       ("open_clip", ("ViT-L-14", "openai"), 224),      # 304M
    "dfn_l14":        ("open_clip", ("ViT-L-14", "dfn2b"), 224),       # 304M, DFN data
    "siglip2_b16":    ("open_clip", ("ViT-B-16-SigLIP2-256", "webli"), 256),  # 93M
    "siglip2_so400m": ("open_clip", ("ViT-SO400M-16-SigLIP2-256", "webli"), 256),  # 428M
    "dinov2_b14":     ("timm", "vit_base_patch14_dinov2.lvd142m", 224),  # 86M, CLS + mean patch
    "dinov2_l14":     ("timm", "vit_large_patch14_dinov2.lvd142m", 224),  # 304M, CLS + mean patch
}

LAION_AES_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac+logos+ava1-l14-linearMSE.pth")


# ----------------------------------------------------------------------------------------------
# extract
# ----------------------------------------------------------------------------------------------

def build_backbone(name: str):
    """Returns (module, fwd(x) -> (B, D) float tensor, torchvision eval transform)."""
    from torchvision import transforms as T
    kind, arg, size = BACKBONES[name]
    bic = T.InterpolationMode.BICUBIC
    if kind == "open_clip":
        import open_clip
        model, _, pre = open_clip.create_model_and_transforms(arg[0], pretrained=arg[1])
        if "MobileCLIP" in arg[0]:
            try:
                from timm.utils import reparameterize_model
                model = reparameterize_model(model)
            except Exception as e:  # noqa: BLE001
                print(f"  reparameterize skipped: {e}", flush=True)
        model = model.visual
        return model, (lambda x: model(x)), pre
    if kind == "hf_clip":
        from transformers import CLIPModel
        model = CLIPModel.from_pretrained(arg)
        tf = T.Compose([T.Resize(size, interpolation=bic), T.CenterCrop(size), T.ToTensor(),
                        T.Normalize(CLIP_MEAN, CLIP_STD)])
        def fwd(x):  # newer transformers return a ModelOutput here instead of a tensor
            out = model.get_image_features(pixel_values=x)
            if not torch.is_tensor(out):
                emb = getattr(out, "image_embeds", None)
                out = emb if emb is not None else model.visual_projection(out.pooler_output)
            return out
        return model, fwd, tf
    if kind == "timm":
        import timm
        if "dinov2" in arg:
            model = timm.create_model(arg, pretrained=True, num_classes=0, img_size=size)

            def fwd(x):
                tok = model.forward_features(x)
                k = getattr(model, "num_prefix_tokens", 1)
                return torch.cat([tok[:, 0], tok[:, k:].mean(1)], dim=1)
            tf = T.Compose([T.Resize(size, interpolation=bic), T.CenterCrop(size), T.ToTensor(),
                            T.Normalize(IMNET_MEAN, IMNET_STD)])
            return model, fwd, tf
        model = timm.create_model(arg, pretrained=True, num_classes=0)
        tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
        return model, (lambda x: model(x)), tf
    raise SystemExit(f"unknown loader {kind}")


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths, root, tf):
        self.paths, self.root, self.tf = paths, root, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(os.path.join(self.root, self.paths[i])) as im:
            return self.tf(im.convert("RGB"))


def extract(args) -> None:
    pairs = pd.read_csv(args.pairs)
    paths = sorted(set(pairs.img_a) | set(pairs.img_b))[: args.limit]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    status = {}
    for name in args.backbones:
        if os.path.exists(os.path.join(args.out, f"{name}_flip.npy")):
            print(f"{name}: already cached", flush=True)
            continue
        t0 = time.time()
        try:
            model, fwd, tf = build_backbone(name)
        except Exception as e:  # noqa: BLE001  one broken download must not stop the others
            print(f"{name}: FAILED to load: {type(e).__name__}: {e}", flush=True)
            status[name] = f"load failed: {e}"
            continue
        model.eval().to(dev)
        n_par = sum(p.numel() for p in model.parameters()) / 1e6
        dl = torch.utils.data.DataLoader(_Images(paths, args.root, tf), batch_size=args.batch,
                                         num_workers=args.workers, pin_memory=dev.type == "cuda")
        out, out_f = [], []
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for x in dl:
                x = x.to(dev, non_blocking=True)
                out.append(fwd(x).float().cpu())
                out_f.append(fwd(torch.flip(x, dims=[3])).float().cpu())
        a, b = torch.cat(out).numpy(), torch.cat(out_f).numpy()
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            print(f"{name}: non-finite features in fp16, redoing in fp32", flush=True)
            out, out_f = [], []
            with torch.no_grad():
                for x in dl:
                    x = x.to(dev)
                    out.append(fwd(x).float().cpu()); out_f.append(fwd(torch.flip(x, dims=[3])).float().cpu())
            a, b = torch.cat(out).numpy(), torch.cat(out_f).numpy()
        np.save(os.path.join(args.out, f"{name}.npy"), a.astype(np.float16))
        np.save(os.path.join(args.out, f"{name}_flip.npy"), b.astype(np.float16))
        pd.DataFrame({"row": range(len(paths)), "img_path": paths}).to_csv(
            os.path.join(args.out, f"{name}_index.csv"), index=False)
        status[name] = f"ok dim={a.shape[1]} params={n_par:.1f}M {time.time() - t0:.0f}s"
        print(f"{name}: {a.shape} params {n_par:.1f}M in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    with open(os.path.join(args.out, f"extract_status_{'_'.join(args.backbones)[:60]}.json"), "w") as f:
        json.dump(status, f, indent=1)


# ----------------------------------------------------------------------------------------------
# heads
# ----------------------------------------------------------------------------------------------

class Head(nn.Module):
    def __init__(self, dim: int, kind: str, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        if kind == "linear":
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        else:
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _acc(logit, df) -> tuple[float, float]:
    c = (logit > 0) == df.label.to_numpy().astype(bool)
    hi = ((df.vote_frac > 0.7) | (df.vote_frac < 0.3)).to_numpy()
    return float(c.mean()), float(c[hi].mean())


def load_set(feats_dir: str, names: list[str], paths: list[str]):
    """Concatenate the named feature sets (each L2-normalised first) in the order of `paths`."""
    xs, xfs = [], []
    for n in names:
        idx = pd.read_csv(os.path.join(feats_dir, f"{n}_index.csv"))
        row = dict(zip(idx.img_path, idx.row))
        sel = np.array([row[p] for p in paths])
        for src, dst in ((f"{n}.npy", xs), (f"{n}_flip.npy", xfs)):
            a = np.load(os.path.join(feats_dir, src)).astype(np.float32)[sel]
            dst.append(a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8))
    return np.concatenate(xs, 1), np.concatenate(xfs, 1)


def series_ctx(x: np.ndarray, series: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(x)
    mean = df.groupby(series).transform("mean").to_numpy(np.float32)
    return np.concatenate([x, x - mean], 1)


def run_heads(X, Xf, splits, kind, seed, variant, dev, epochs=30, lr=1e-3, bs=256):
    torch.manual_seed(seed); np.random.seed(seed)
    tr_df, ia, ib = splits["train"]
    tr_imgs = np.unique(np.concatenate([ia, ib]))
    mean, std = X[tr_imgs].mean(0), X[tr_imgs].std(0) + 1e-6
    Xt = torch.from_numpy((X - mean) / std).to(dev)
    Xft = torch.from_numpy((Xf - mean) / std).to(dev)
    model = Head(X.shape[1], kind).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n = len(tr_df)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    y = torch.tensor(tr_df.label.to_numpy(), dtype=torch.float32, device=dev)
    ia_t, ib_t = torch.from_numpy(ia).to(dev), torch.from_numpy(ib).to(dev)
    g = torch.Generator().manual_seed(seed)

    def score_all():
        model.eval()
        with torch.no_grad():
            s = model(Xt)
            if variant == "tta":
                s = (s + model(Xft)) / 2
        return s.cpu().numpy()

    best = (-1, None, -1)
    for ep in range(epochs):
        model.train()
        for b in torch.randperm(n, generator=g).split(bs):
            b = b.to(dev)
            if variant == "tta":  # flip augmentation in feature space, one coin per image
                fa = torch.where(torch.rand(len(b), 1, device=dev) < 0.5, Xt[ia_t[b]], Xft[ia_t[b]])
                fb = torch.where(torch.rand(len(b), 1, device=dev) < 0.5, Xt[ib_t[b]], Xft[ib_t[b]])
            else:
                fa, fb = Xt[ia_t[b]], Xt[ib_t[b]]
            s = model(torch.cat([fa, fb]))
            sa, sb = s.chunk(2)
            loss = F.binary_cross_entropy_with_logits(sa - sb, y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        s = score_all()
        vdf, va, vb = splits["val"]
        va_all, _ = _acc(s[va] - s[vb], vdf)
        if va_all > best[0]:
            best = (va_all, s, ep)
    s = best[1]
    res = {"best_epoch": best[2]}
    for sp in ("val", "test"):
        df, a, b = splits[sp]
        res[f"{sp}_all"], res[f"{sp}_hi"] = _acc(s[a] - s[b], df)
    return res, s


def heads(args) -> None:
    pairs = pd.read_csv(args.pairs, dtype={"pair_id": str, "series_id": str})
    paths = sorted(set(pairs.img_a) | set(pairs.img_b))
    pos = {p: i for i, p in enumerate(paths)}
    ser = pd.concat([pairs[["img_a", "series_id"]].rename(columns={"img_a": "p"}),
                     pairs[["img_b", "series_id"]].rename(columns={"img_b": "p"})]).drop_duplicates("p")
    series = ser.set_index("p").loc[paths, "series_id"].to_numpy()
    splits = {}
    for sp in ("train", "val", "test"):
        df = pairs[pairs.split == sp].reset_index(drop=True)
        splits[sp] = (df, df.img_a.map(pos).to_numpy(), df.img_b.map(pos).to_numpy())

    avail = sorted(os.path.basename(p)[:-len("_flip.npy")]
                   for p in glob.glob(os.path.join(args.feats, "**", "*_flip.npy"), recursive=True))
    feats_dirs = {n: os.path.dirname(glob.glob(os.path.join(args.feats, "**", f"{n}_flip.npy"), recursive=True)[0])
                  for n in avail}
    print("feature sets:", avail, flush=True)
    sets = [[n] for n in avail]
    for combo in args.combos:
        names = combo.split("+")
        if all(n in avail for n in names):
            sets.append(names)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    rows = []

    # LAION aesthetic predictor v2 (CLIP L/14 + MLP), zero-shot: no training on Phototriage at all.
    if "clip_l14" in avail:
        try:
            rows += laion_zero_shot(feats_dirs["clip_l14"], paths, splits)
        except Exception as e:  # noqa: BLE001
            print("laion aesthetic skipped:", e, flush=True)

    for names in sets:
        X, Xf = [], []
        for n in names:
            a, b = load_set(feats_dirs[n], [n], paths)
            X.append(a); Xf.append(b)
        X, Xf = np.concatenate(X, 1), np.concatenate(Xf, 1)
        tag = "+".join(names)
        for variant in args.variants:
            Xv, Xfv = (series_ctx(X, series), series_ctx(Xf, series)) if variant == "ctx" else (X, Xf)
            for kind in args.head_kinds:
                for seed in args.seeds:
                    t0 = time.time()
                    res, _ = run_heads(Xv, Xfv, splits, kind, seed, variant, dev, epochs=args.epochs)
                    rows.append({"set": tag, "variant": variant, "head": kind, "seed": seed,
                                 "dim": Xv.shape[1], **res, "sec": round(time.time() - t0, 1)})
                    r = rows[-1]
                    print(f"{tag:28s} {variant:4s} {kind:6s} s{seed}: val {r['val_all']:.3f}/hi {r['val_hi']:.3f}"
                          f"  test {r['test_all']:.3f}/hi {r['test_hi']:.3f}  ep{r['best_epoch']} {r['sec']}s",
                          flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "runs.csv"), index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    agg = runs.groupby(["set", "variant", "head"]).agg(
        n=("seed", "size"), dim=("dim", "first"),
        val_all=("val_all", "mean"), val_hi=("val_hi", "mean"), val_hi_std=("val_hi", "std"),
        test_all=("test_all", "mean"), test_hi=("test_hi", "mean"), test_hi_std=("test_hi", "std"),
    ).reset_index().sort_values("val_hi", ascending=False)
    agg.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(agg.round(3).to_string(index=False))


def laion_zero_shot(feats_dir, paths, splits) -> list[dict]:
    import urllib.request
    dst = "/tmp/laion_aes_v2.pth"
    if not os.path.exists(dst):
        urllib.request.urlretrieve(LAION_AES_URL, dst)
    sd = torch.load(dst, map_location="cpu")
    mlp = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                        nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
    mlp.load_state_dict({k.replace("layers.", ""): v for k, v in sd.items()})
    X, Xf = load_set(feats_dir, ["clip_l14"], paths)  # L2-normalised, as the predictor expects
    out = []
    with torch.no_grad():
        for variant, s in (("base", mlp(torch.from_numpy(X)).squeeze(-1).numpy()),
                           ("tta", ((mlp(torch.from_numpy(X)) + mlp(torch.from_numpy(Xf))) / 2).squeeze(-1).numpy())):
            r = {"set": "laion_aesthetic_v2", "variant": variant, "head": "zero-shot", "seed": 0, "dim": 768,
                 "best_epoch": -1, "sec": 0}
            for sp in ("val", "test"):
                df, a, b = splits[sp]
                r[f"{sp}_all"], r[f"{sp}_hi"] = _acc(s[a] - s[b], df)
            print(f"laion_aesthetic_v2 {variant}: val {r['val_all']:.3f}/hi {r['val_hi']:.3f} "
                  f"test {r['test_all']:.3f}/hi {r['test_hi']:.3f}", flush=True)
            out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--root", required=True)
    e.add_argument("--pairs", default="data/processed/pairs.csv")
    e.add_argument("--out", default="probe_feats")
    e.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit", type=int)
    h = sub.add_parser("heads")
    h.add_argument("--feats", required=True, help="folder (searched recursively) with <name>_flip.npy files")
    h.add_argument("--pairs", default="data/processed/pairs.csv")
    h.add_argument("--out", default="probe")
    h.add_argument("--combos", nargs="*", default=[
        "clip_l14+dinov2_l14", "siglip2_so400m+dinov2_l14", "clip_l14+siglip2_so400m",
        "clip_b16+dinov2_b14", "dfn_l14+dinov2_l14", "clip_l14+dfn_l14"])
    h.add_argument("--variants", nargs="+", default=["base", "tta", "ctx"])
    h.add_argument("--head-kinds", nargs="+", default=["linear", "mlp"])
    h.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    h.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(argv)
    extract(a) if a.cmd == "extract" else heads(a)


if __name__ == "__main__":
    main()

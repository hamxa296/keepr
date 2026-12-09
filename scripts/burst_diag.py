"""Diagnose burst failures on private hand-labelled bursts (BEST_ format), laptop only.

Scores every labelled burst with: the locked student, frozen-teacher heads trained on the cached
Phototriage features (same recipe as keepr.probe), and simple cues (brightness, sharpness).
Image features are cached OUTSIDE the repo (--cache); only aggregate numbers are printed/saved.

  python scripts/burst_diag.py --roots <dev root> <bursts root> --ckpt kout_final/<run>_best.pt \
      --feats kout_probe/probe_feats --cache %USERPROFILE%/keepr_private --out results/bursts_check/diag.json
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.probe import BACKBONES, Head, build_backbone, load_set  # noqa: E402

HEADS = {  # name -> (feature sets, head kind); best probe configs (D25)
    "teacher_l14+sig": (["clip_l14", "siglip2_so400m"], "mlp"),
    "teacher_sig": (["siglip2_so400m"], "mlp"),
    "teacher_l14": (["clip_l14"], "mlp"),
    "mobileclip2_frozen": (["mobileclip2_s0"], "linear"),
}


def collect(roots):
    rows = []
    for root in roots:
        for d in sorted(Path(root).glob("burst_*")):
            fs = sorted(f for f in d.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg"))
            best = [f.name.upper().startswith("BEST_") or f.parent != d for f in fs]
            if not any(best) or all(best):
                continue
            for f, b in zip(fs, best):
                rows.append(dict(set=Path(root).name, burst=f"{Path(root).name}/{d.name}", path=str(f),
                                 best=b, candid="candid" in d.name.lower()))
    return pd.DataFrame(rows)


def load_img(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((1024, 1024))
    return im


@torch.no_grad()
def extract(df, name, cache):
    import pickle
    f = Path(cache) / f"{name}.pkl"  # path -> (2, D); pickle, since npz mangles Windows paths as keys
    have = pickle.load(open(f, "rb")) if f.exists() else {}
    todo = [p for p in df.path if p not in have]
    if todo:
        model, fwd, tf = build_backbone(name); model.eval()
        for i, p in enumerate(todo):
            x = tf(load_img(p))[None]
            have[p] = torch.cat([fwd(x), fwd(torch.flip(x, [-1]))]).float().numpy()
            if i % 50 == 0:
                print(f"  {name} {i}/{len(todo)}", flush=True)
        pickle.dump(have, open(f, "wb"))
    return np.stack([have[p] for p in df.path])  # (N, 2, D): as shown, mirrored


def train_head(feats_dir, names, kind, pairs, seed, epochs=30, lr=1e-3, bs=256):
    """keepr.probe.run_heads recipe (tta variant), returning the best-epoch head + standardiser."""
    paths = sorted(set(pairs.img_a) | set(pairs.img_b)); pos = {p: i for i, p in enumerate(paths)}
    X, Xf = load_set(feats_dir, names, paths)
    tr = pairs[pairs.split == "train"]; va = pairs[pairs.split == "val"]
    ia, ib = tr.img_a.map(pos).to_numpy(), tr.img_b.map(pos).to_numpy()
    imgs = np.unique(np.concatenate([ia, ib])); mean, std = X[imgs].mean(0), X[imgs].std(0) + 1e-6
    Xt, Xft = torch.from_numpy((X - mean) / std), torch.from_numpy((Xf - mean) / std)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    m = Head(X.shape[1], kind); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    n = len(tr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((n + bs - 1) // bs), pct_start=0.05)
    y = torch.tensor(tr.label.to_numpy(), dtype=torch.float32); ia_t, ib_t = torch.from_numpy(ia), torch.from_numpy(ib)
    va_a, va_b, va_y = va.img_a.map(pos).to_numpy(), va.img_b.map(pos).to_numpy(), va.label.to_numpy().astype(bool)
    best = (-1, None)
    for _ in range(epochs):
        m.train()
        for b in torch.randperm(n, generator=g).split(bs):
            fa = torch.where(torch.rand(len(b), 1) < 0.5, Xt[ia_t[b]], Xft[ia_t[b]])
            fb = torch.where(torch.rand(len(b), 1) < 0.5, Xt[ib_t[b]], Xft[ib_t[b]])
            sa, sb = m(torch.cat([fa, fb])).chunk(2)
            loss = F.binary_cross_entropy_with_logits(sa - sb, y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            s = ((m(Xt) + m(Xft)) / 2).numpy()
        acc = float(((s[va_a] - s[va_b] > 0) == va_y).mean())
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1]); m.eval()
    return m, mean, std, best[0]


def l2(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)


@torch.no_grad()
def student_scores(df, ckpt):
    from keepr.models import build_model
    from keepr.data import build_transform
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    tf = build_transform(cfg["data"]["image_size"], False, cfg["data"].get("norm", "imagenet"))
    out = []
    for p in df.path:
        x = tf(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))[None]
        out.append(float((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2))
    return np.array(out)


def cues(df):
    import cv2
    br, sh = [], []
    for p in df.path:
        a = np.asarray(load_img(p)); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        br.append(g.mean()); sh.append(np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()))
    return np.array(br), np.array(sh)


def metrics(df, col):
    top1, pw, ch = [], [], []
    for _, b in df.groupby("burst"):
        s, y = b[col].to_numpy(), b.best.to_numpy()
        top1.append(bool(y[s.argmax()])); ch.append(y.mean())
        pw += [float(a > c) + 0.5 * float(a == c) for a in s[y] for c in s[~y]]
    return dict(bursts=len(top1), top1=round(float(np.mean(top1)), 3), chance=round(float(np.mean(ch)), 3),
                pairwise=round(float(np.mean(pw)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feats", default="kout_probe/probe_feats"); ap.add_argument("--pairs", default="data/processed/pairs.csv")
    ap.add_argument("--cache", default=str(Path.home() / "keepr_private")); ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
    df = collect(a.roots); print(df.groupby("set").burst.nunique().to_dict(), len(df), "images", flush=True)
    df["student"] = student_scores(df, a.ckpt)
    df["brightness"], df["sharpness"] = cues(df)
    df["random"] = np.random.default_rng(0).random(len(df))
    pairs = pd.read_csv(a.pairs, dtype={"pair_id": str, "series_id": str})
    feats = {}
    for n in sorted({n for ns, _ in HEADS.values() for n in ns}):
        try:
            feats[n] = extract(df, n, a.cache)
        except Exception as e:  # noqa: BLE001  (e.g. a teacher download failed)
            print(f"skipping {n}: {str(e)[:200]}", flush=True)
    heads_ok = {h: v for h, v in HEADS.items() if all(n in feats for n in v[0])}
    head_val = {}
    for h, (names, kind) in heads_ok.items():
        X = np.concatenate([l2(feats[n]) for n in names], -1)  # (N, 2, D)
        s = np.zeros(len(df)); vs = []
        for seed in a.seeds:
            m, mean, std, v = train_head(a.feats, names, kind, pairs, seed); vs.append(v)
            Z = torch.from_numpy(((X - mean) / std).astype(np.float32))
            with torch.no_grad():
                s += ((m(Z[:, 0]) + m(Z[:, 1])) / 2).numpy()
        df[h] = s / len(a.seeds); head_val[h] = round(float(np.mean(vs)), 3)
        print(h, "phototriage val all", head_val[h], flush=True)
    cols = ["student", *heads_ok, "brightness", "sharpness", "random"]
    res = {"head_val_all": head_val, "n_images": len(df)}
    for name, sub in [("all", df), *[(s, df[df.set == s]) for s in df.set.unique()],
                      ("posed", df[~df.candid]), ("candid", df[df.candid])]:
        res[name] = {c: metrics(sub, c) for c in cols}
    # how much does the student follow brightness within a burst?
    rho = [b[["student", "brightness"]].corr("spearman").iloc[0, 1] for _, b in df.groupby("burst") if len(b) > 2]
    res["student_vs_brightness_spearman_within_burst"] = round(float(np.nanmean(rho)), 3)
    res["student_top_is_brightest"] = round(float(np.mean([b.student.argmax() == b.brightness.argmax() for _, b in df.groupby("burst")])), 3)
    res["best_is_brightest"] = round(float(np.mean([b.best.to_numpy()[b.brightness.argmax()] for _, b in df.groupby("burst")])), 3)
    df.drop(columns=["path"]).to_csv(Path(a.cache) / "diag_scores.csv", index=False)  # private: has burst names
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

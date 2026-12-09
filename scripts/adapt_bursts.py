"""Adapt the locked student to real phone bursts with in-domain pairwise labels, on the laptop CPU.

Photos never leave the laptop. Training data: hand pair labels from scripts/label_pairs.py (L/R = a
clear pick, T = tie -> soft target 0.5, S = skipped), optionally teacher pseudo-label pairs
(--pseudo CSV: left,right,p). Held out by burst: --val-frac of the labelled bursts (model selection),
and the BEST_-format burst roots (--test-roots), which are never trained on.

Recipe: Bradley-Terry BCE on s(A) - s(B); BatchNorm frozen (tiny batches, keep the Phototriage
statistics); L2-SP anchor to the starting weights so the model can't drift far from what it learned
on Phototriage; phone-style augmentation applied independently per photo (JPEG recompression,
small exposure jitter) so a brighter or more compressed copy is not preferred for that alone.

  python scripts/adapt_bursts.py --ckpt kout_final/<run>_best.pt --labels %USERPROFILE%/keepr_private/pair_labels.csv \
      --test-roots <dev root> <bursts root> --out %USERPROFILE%/keepr_private/adapt
"""
import argparse, io, json, random, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402

SHORT = 288  # cached thumbnail short side


class Imgs:
    def __init__(self): self.c = {}

    def __call__(self, p):
        if p not in self.c:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.draft("RGB", (SHORT * 2, SHORT * 2))
            w, h = im.size; s = SHORT / min(w, h)
            self.c[p] = im.resize((max(SHORT, round(w * s)), max(SHORT, round(h * s))), Image.BICUBIC)
        return self.c[p]


def phone_aug(im, rng):
    if rng.random() < 0.7:  # JPEG recompression (WhatsApp-style)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=rng.randint(35, 90)); buf.seek(0); im = Image.open(buf).convert("RGB")
    if rng.random() < 0.5:  # small exposure change
        im = T.functional.adjust_brightness(im, rng.uniform(0.85, 1.15))
    return im


SYN_KINDS = ["motion", "defocus", "dark", "bright", "jpeg", "noise", "tilt"]


def degrade(im, rng, kinds=None):
    """Random phone-style miss, strengths for the 288-px cache (synthetic pair: clean > degraded)."""
    k = rng.choice(kinds or SYN_KINDS)
    if k == "motion":
        n = rng.randint(5, 11); a = np.asarray(im, np.float32)
        return Image.fromarray(sum(np.roll(a, i - n // 2, axis=rng.choice([0, 1])) for i in range(n)).__truediv__(n).clip(0, 255).astype(np.uint8))
    if k == "defocus": return im.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 3.5)))
    if k == "dark": return T.functional.adjust_brightness(im, rng.uniform(0.35, 0.65))
    if k == "bright": return T.functional.adjust_brightness(im, rng.uniform(1.4, 2.0))
    if k == "jpeg":
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=rng.randint(5, 18)); buf.seek(0); return Image.open(buf).convert("RGB")
    if k == "noise":
        a = np.asarray(im, np.float32) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(15, 35), (im.size[1], im.size[0], 3))
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return im.rotate(rng.choice([-1, 1]) * rng.uniform(6, 15), resample=Image.BICUBIC)


def pair_tensors(pa, pb, imgs, norm, train, rng, kinds=None):
    a = imgs(pa)
    b = degrade(a, rng, kinds) if pb == "SYN" else imgs(pb)
    nz = T.Normalize(*norm_stats(norm))
    if not train:
        tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), nz])
        return tf(a), tf(b)
    a, b = phone_aug(a, rng), phone_aug(b, rng)
    sc, flip = rng.uniform(0.8, 1.0), rng.random() < 0.5  # shared crop scale + flip (D16)
    out = []
    for im in (a, b):
        w, h = im.size; cw, ch = int(w * sc ** 0.5), int(h * sc ** 0.5)
        x0, y0 = int((w - cw) * rng.random()), int((h - ch) * rng.random())
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if flip: im = ImageOps.mirror(im)
        out.append(T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), nz])(im))
    return out


def collect_roots(roots):
    rows = []
    for root in roots:
        for d in sorted(Path(root).glob("burst_*")):
            fs = sorted(f for f in d.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg"))
            best = [f.name.upper().startswith("BEST_") or f.parent != d for f in fs]
            if any(best) and not all(best):
                rows += [dict(burst=f"{Path(root).name}/{d.name}", path=str(f), best=b, candid="candid" in d.name.lower())
                         for f, b in zip(fs, best)]
    return pd.DataFrame(rows)


@torch.no_grad()
def score_paths(m, paths, imgs, norm):
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm_stats(norm))])
    out = {}
    for p in paths:
        x = tf(imgs(p))[None]
        out[p] = float((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2)
    return out


def burst_metrics(df, s):
    top1, pw, margin = [], [], []
    for _, b in df.groupby("burst"):
        v, y = np.array([s[p] for p in b.path]), b.best.to_numpy()
        o = np.sort(v)[::-1]; top1.append(bool(y[v.argmax()])); margin.append(o[0] - o[1])
        pw += [float(a > c) for a in v[y] for c in v[~y]]
    top1, margin = np.array(top1), np.array(margin)
    k = max(1, round(0.8 * len(top1))); keep = np.argsort(-margin)[:k]
    return dict(bursts=len(top1), top1=round(float(top1.mean()), 3), top1_cov80=round(float(top1[keep].mean()), 3),
                pairwise=round(float(np.mean(pw)), 3))


def pair_acc(pairs, s):
    d = pairs[pairs.label.isin(["L", "R"])]
    if not len(d): return None
    return round(float(np.mean([(s[l] > s[r]) == (y == "L") for l, r, y in zip(d.left, d.right, d.label)])), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--pseudo"); ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--test-roots", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--l2sp", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--tie-weight", type=float, default=0.5)
    ap.add_argument("--synthetic", action="store_true", help="add clean-vs-degraded pairs from train photos")
    ap.add_argument("--syn-kinds", nargs="+", default=None, help=f"subset of {SYN_KINDS} (held-out-damage check)")
    ap.add_argument("--synthetic-weight", type=float, default=1.0); ap.add_argument("--synthetic-frac", type=float, default=1.0)
    ap.add_argument("--synth-test", type=int, default=120, help="held-out photos for the synthetic-miss test (0 = off)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); rng = random.Random(a.seed); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]; norm = cfg["data"].get("norm", "imagenet")
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"])
    anchor = {k: v.detach().clone() for k, v in m.named_parameters()}

    lab = pd.read_csv(a.labels); lab = lab[lab.label != "S"].drop_duplicates(["left", "right"], keep="last")
    bursts = sorted(lab.burst.unique()); random.Random(a.seed).shuffle(bursts)
    val_b = set(bursts[: max(1, int(a.val_frac * len(bursts)))])
    tr, va = lab[~lab.burst.isin(val_b)], lab[lab.burst.isin(val_b)]
    train = [(l, r, {"L": 1.0, "R": 0.0, "T": 0.5}[y], 1.0 if y != "T" else a.tie_weight) for l, r, y in zip(tr.left, tr.right, tr.label)]
    if a.pseudo:
        ps = pd.read_csv(a.pseudo); vb_paths = set(va.left) | set(va.right)
        train += [(l, r, p, a.pseudo_weight) for l, r, p in zip(ps.left, ps.right, ps.p) if l not in vb_paths and r not in vb_paths]
    if a.synthetic:  # in-domain synthetic misses on TRAIN-split photos only (RankIQA-style ranking pairs)
        tp = sorted(set(tr.left) | set(tr.right)); syn = [(p, "SYN", 1.0, a.synthetic_weight) for p in tp]
        if a.synthetic_frac < 1: syn = random.Random(a.seed).sample(syn, int(a.synthetic_frac * len(syn)))
        train += syn
    test = collect_roots(a.test_roots)
    print(f"train pairs {len(train)} ({len(tr)} hand), val pairs {len(va)} ({va.label.isin(['L','R']).sum()} decisive), "
          f"test bursts {test.burst.nunique() if len(test) else 0}", flush=True)

    imgs = Imgs()
    eval_paths = sorted(set(va.left) | set(va.right) | set(test.path if len(test) else []))

    def evaluate(tag):
        m.eval(); s = score_paths(m, eval_paths, imgs, norm)
        r = {"val_pair_acc": pair_acc(va, s)}
        if len(test):
            r["test_all"] = burst_metrics(test, s)
            for k in ("posed", "candid"):
                sub = test[test.candid == (k == "candid")]
                if len(sub): r[f"test_{k}"] = burst_metrics(sub, s)
        from eval_pair_labels import evaluate as pe
        r["val_pairs"] = pe(s, va)
        if a.synth_test and len(test):
            from synthetic_misses import run, photos
            r["synth_test"] = run(m, photos(a.test_roots, a.synth_test), norm)
        print(tag, json.dumps(r), flush=True); return r

    hist = [{"epoch": -1, **evaluate("before")}]
    best = (hist[0]["val_pair_acc"] or 0, -1)
    torch.save({**ck, "epoch": -1}, out / "best.pt")
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0)
    for ep in range(a.epochs):
        m.train()
        for mod in m.modules():  # freeze BatchNorm statistics
            if isinstance(mod, torch.nn.BatchNorm2d): mod.eval()
        rng.shuffle(train); tot = 0
        for i in range(0, len(train), a.batch):
            bt = train[i: i + a.batch]
            xa, xb = zip(*[pair_tensors(l, r, imgs, norm, True, rng, a.syn_kinds) for l, r, _, _ in bt])
            y = torch.tensor([t for *_, t, _ in bt]); w = torch.tensor([w for *_, w in bt])
            logit = m(torch.stack(xa), torch.stack(xb))
            loss = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum() / w.sum()
            reg = sum(((p - anchor[k]) ** 2).sum() for k, p in m.named_parameters())
            opt.zero_grad(); (loss + a.l2sp * reg).backward(); opt.step(); tot += float(loss) * len(bt)
        r = evaluate(f"epoch {ep} loss {tot / len(train):.3f}"); hist.append({"epoch": ep, "loss": tot / len(train), **r})
        if (r["val_pair_acc"] or 0) > best[0]:
            best = (r["val_pair_acc"], ep)
            torch.save({"model": m.state_dict(), "epoch": ep, "val_acc": ck.get("val_acc"), "cfg": cfg,
                        "adapt": {"from": Path(a.ckpt).name, **{k: v for k, v in vars(a).items() if k not in ("labels", "pseudo", "test_roots", "out")}}},
                       out / "best.pt")
    torch.save({"model": m.state_dict(), "epoch": a.epochs - 1, "val_acc": ck.get("val_acc"), "cfg": cfg,
                "adapt": {"from": Path(a.ckpt).name, **{k: v for k, v in vars(a).items() if k not in ("labels", "pseudo", "test_roots", "out")}}},
               out / "last.pt")
    res = {"best_epoch": best[1], "best_val_pair_acc": best[0], "history": hist, "n_train": len(train), "n_hand": len(tr)}
    (out / "adapt_result.json").write_text(json.dumps(res, indent=1))
    print("best epoch", best[1], "val pair acc", best[0])


if __name__ == "__main__":
    main()

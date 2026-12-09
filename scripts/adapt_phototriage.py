"""Robustness fine-tune on Phototriage (D31 option A): Phototriage pairs + synthetic misses made from
Phototriage train photos (a photo beats its own damaged copy, RankIQA-style). No private data in training;
phone/wedding photos are test only. Runs on CPU from the 256-px copy (python -m keepr.resize).

  python scripts/adapt_phototriage.py --ckpt kout_final/<run>_best.pt --root <phototriage-256> \
      --pairs data/processed/pairs_256.csv --out <dir> [--steps 1500 --eval-every 500]
Selection (fixed before looking at any phone-photo result): at every eval, val_syn = accuracy of
clean-over-damaged on a fixed set of Phototriage VAL photos (all damage kinds, fixed seeds). The chosen
step maximises val_syn among steps whose val all-pairs accuracy is within --margin (1 pt) of step 0
(non-inferiority on Phototriage); step 0 = the locked model. best.pt and last.pt are always written.
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402
from adapt_bursts import degrade, phone_aug  # noqa: E402


def load(root, p, cache, short=256):
    """Decode once, downscale to a 256-px short side (same as keepr.resize), so full-size originals on
    Kaggle and the 256-px laptop copy train identically."""
    if p not in cache:
        im = ImageOps.exif_transpose(Image.open(Path(root) / p)).convert("RGB")
        w, h = im.size
        if min(w, h) > short:
            s = short / min(w, h); im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        cache[p] = im
    return cache[p]


def crop_pair(a, b, rng, nz):
    sc, flip = rng.uniform(0.8, 1.0), rng.random() < 0.5  # shared crop + flip (D16)
    out = []
    for im in (a, b):
        w, h = im.size; cw, ch = int(w * sc ** 0.5), int(h * sc ** 0.5)
        x0, y0 = int((w - cw) * rng.random()), int((h - ch) * rng.random())
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if flip: im = ImageOps.mirror(im)
        out.append(T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), nz])(im))
    return out


@torch.no_grad()
def scores(m, root, paths, nz, cache):
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), nz]); s = {}
    dev = next(m.parameters()).device
    for i in range(0, len(paths), 64):
        ps = paths[i:i + 64]; x = torch.stack([tf(load(root, p, cache)) for p in ps]).to(dev)
        v = (m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2
        s.update(zip(ps, v.tolist()))
    return s


@torch.no_grad()
def val_syn(m, root, imgs, nz, cache):
    from adapt_bursts import SYN_KINDS
    dev = next(m.parameters()).device; tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), nz]); hit = []
    for k in SYN_KINDS:
        xa, xb = [], []
        for i, p in enumerate(imgs):
            im = load(root, p, cache); xa.append(tf(im)); xb.append(tf(degrade(im, random.Random(1000 * i + len(k)), [k])))
        for j in range(0, len(xa), 64):
            a = torch.stack(xa[j:j + 64]).to(dev); b = torch.stack(xb[j:j + 64]).to(dev)
            hit += ((m.scorer(a) + m.scorer(torch.flip(a, [-1]))) > (m.scorer(b) + m.scorer(torch.flip(b, [-1])))).tolist()
    return round(float(np.mean(hit)), 4)


def acc(df, s):
    c = (np.array([s[a] - s[b] for a, b in zip(df.img_a, df.img_b)]) > 0) == df.label.to_numpy().astype(bool)
    hi = ((df.vote_frac > 0.7) | (df.vote_frac < 0.3)).to_numpy()
    return round(float(c.mean()), 4), round(float(c[hi].mean()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True); ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16, help="Phototriage pairs per step (+ the same number of synthetic pairs)")
    ap.add_argument("--syn-ratio", type=float, default=1.0); ap.add_argument("--syn-kinds", nargs="+", default=None)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--l2sp", type=float, default=1e-2)
    ap.add_argument("--margin", type=float, default=0.01); ap.add_argument("--syn-val-n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]; nz = T.Normalize(*norm_stats(cfg["data"].get("norm", "imagenet")))
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev); print("device", dev, flush=True)
    anchor = {k: v.detach().clone() for k, v in m.named_parameters()}
    pairs = pd.read_csv(a.pairs, dtype={"pair_id": str, "series_id": str})
    tr, va, te = (pairs[pairs.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    tr_imgs = sorted(set(tr.img_a) | set(tr.img_b)); cache = {}
    eval_paths = sorted(set(va.img_a) | set(va.img_b) | set(te.img_a) | set(te.img_b))
    syn_imgs = random.Random(123).sample(sorted(set(va.img_a) | set(va.img_b)), a.syn_val_n)

    def evaluate(step):
        m.eval(); s = scores(m, a.root, eval_paths, nz, cache)
        r = dict(step=step, val_all=acc(va, s)[0], val_hi=acc(va, s)[1], test_all=acc(te, s)[0], test_hi=acc(te, s)[1],
                 val_syn=val_syn(m, a.root, syn_imgs, nz, cache))
        print(json.dumps(r), flush=True); return r

    def save(path, step):
        torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}, "epoch": step, "val_acc": hist[-1]["val_all"], "cfg": cfg,
                    "adapt": {"from": Path(a.ckpt).name, "recipe": "phototriage+synthetic", **{k: v for k, v in vars(a).items() if k not in ("root", "pairs", "out")}}},
                   out / path)

    hist = [evaluate(0)]; best = hist[0]; floor = hist[0]["val_all"] - a.margin
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0)
    order = list(range(len(tr))); rng.shuffle(order); pos = 0; t0 = time.time()
    for step in range(1, a.steps + 1):
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d): mod.eval()
        if pos + a.batch > len(order): rng.shuffle(order); pos = 0
        idx = order[pos:pos + a.batch]; pos += a.batch
        xa, xb, y = [], [], []
        for i in idx:
            r = tr.iloc[i]
            A, B = crop_pair(phone_aug(load(a.root, r.img_a, cache), rng), phone_aug(load(a.root, r.img_b, cache), rng), rng, nz)
            xa.append(A); xb.append(B); y.append(float(r.label))
        for _ in range(int(round(a.syn_ratio * a.batch))):
            im = load(a.root, rng.choice(tr_imgs), cache)
            A, B = crop_pair(phone_aug(im, rng), phone_aug(degrade(im, rng, a.syn_kinds), rng), rng, nz)
            if rng.random() < 0.5: xa.append(A); xb.append(B); y.append(1.0)
            else: xa.append(B); xb.append(A); y.append(0.0)
        logit = m(torch.stack(xa).to(dev), torch.stack(xb).to(dev))
        loss = F.binary_cross_entropy_with_logits(logit, torch.tensor(y, device=dev))
        reg = sum(((p - anchor[k]) ** 2).sum() for k, p in m.named_parameters())
        opt.zero_grad(); (loss + a.l2sp * reg).backward(); opt.step()
        if len(cache) > 6000: cache.clear()
        if step % 50 == 0: print(f"step {step} loss {float(loss):.3f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(step); hist.append(r)
            if r["val_all"] >= floor and r["val_syn"] > best["val_syn"]:
                best = r; save("best.pt", step)
    save("last.pt", a.steps)
    if best["step"] == 0:
        torch.save({**ck, "epoch": 0}, out / "best.pt")
    (out / "result.json").write_text(json.dumps({"best": best, "history": hist}, indent=1))
    print("best", json.dumps(best))


if __name__ == "__main__":
    main()

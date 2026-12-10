"""Task 5: robustness and calibration of the final model on Phototriage TEST pairs.

  python scripts/stress_test.py --ckpt <best.pt> --root $DATA --pairs data/processed/pairs.csv --out <dir>

1. Calibration: temperature T fitted on val; reliability diagram, ECE, accuracy at each coverage,
   and the app's "Not sure" rule (confidence max(p, 1-p) < 0.6, app/lib/bursts.ts).
2. Stress curves: both photos of every test pair get the same damage at 5 strengths (blur, low light,
   JPEG, occlusion). Reports hi-agree accuracy and the Not-sure rate at each strength. Also: does the
   model prefer a photo over its own damaged copy (detection rate vs strength)?
3. OOD: pairs the model was never meant to judge (noise, flat colour, gradients, text pages, heavy blur
   on both, the same photo twice). The ideal answer is "Not sure"; reports how often it says so.
Images are downscaled to a 256-px short side first (as in training), then centre-crop 224, flip TTA.
"""
import argparse, io, json, random, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402
from keepr.evaluate import ece, fit_temperature, plot_reliability  # noqa: E402

NOT_SURE = 0.6


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")


def occlude(im, frac, seed):
    """Grey box covering `frac` of the image area, random position (fixed per photo)."""
    if frac <= 0: return im
    r = random.Random(seed); w, h = im.size; bw, bh = int(w * frac ** .5), int(h * frac ** .5)
    x, y = r.randint(0, w - bw), r.randint(0, h - bh); im = im.copy()
    ImageDraw.Draw(im).rectangle([x, y, x + bw, y + bh], fill=(128, 128, 128)); return im


def low_light(im, f):
    """Exposure cut by factor f plus sensor-like noise that grows as light drops."""
    if f >= 1: return im
    a = np.asarray(ImageEnhance.Brightness(im).enhance(f), np.float32)
    a += np.random.default_rng(0).normal(0, 12 * (1 - f), a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


# level 0 = clean; strengths for a 256-px short side
STRESS = {
    "blur": ([0, 1, 2, 3, 5], lambda im, s, k: im.filter(ImageFilter.GaussianBlur(s)) if s else im),
    "low_light": ([1, .7, .5, .3, .15], lambda im, s, k: low_light(im, s)),
    "jpeg": ([100, 50, 25, 10, 5], lambda im, s, k: jpeg(im, s) if s < 100 else im),
    "occlusion": ([0, .05, .15, .3, .5], lambda im, s, k: occlude(im, s, k)),
}


def ood_pairs(rng, n=100):
    """Synthetic out-of-distribution images, made on the fly (no data to ship)."""
    def noise(): return Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    def flat(): return Image.new("RGB", (256, 256), tuple(int(v) for v in rng.integers(0, 256, 3)))
    def grad():
        a = np.linspace(0, 255, 256)[None, :, None] * rng.random(3)[None, None] + rng.integers(0, 80, 3)
        return Image.fromarray(np.repeat(a, 256, 0).clip(0, 255).astype(np.uint8))
    def text():
        im = Image.new("RGB", (256, 256), (250, 250, 245)); d = ImageDraw.Draw(im)
        for y in range(10, 250, 14):
            d.text((10, y), "".join(chr(int(c)) for c in rng.integers(97, 123, 38)), fill=(20, 20, 20))
        return im
    kinds = {"noise": noise, "flat_colour": flat, "gradient": grad, "text_page": text}
    return {k: [(f(), f()) for _ in range(n)] for k, f in kinds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev)
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm_stats(cfg["data"].get("norm", "imagenet")))])

    @torch.no_grad()
    def score(ims):
        s = []
        for i in range(0, len(ims), 128):
            x = torch.stack([tf(im) for im in ims[i:i + 128]]).to(dev)
            s += ((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2).tolist()
        return np.array(s)

    cache = {}
    def load(p):
        if p not in cache:
            im = ImageOps.exif_transpose(Image.open(Path(a.root) / p)).convert("RGB"); w, h = im.size; s = 256 / min(w, h)
            cache[p] = im.resize((round(w * s), round(h * s)), Image.BICUBIC) if s < 1 else im
        return cache[p]

    pairs = pd.read_csv(a.pairs, dtype={"pair_id": str, "series_id": str})
    va, te = (pairs[pairs.split == s].reset_index(drop=True) for s in ("val", "test"))
    res = {"ckpt": Path(a.ckpt).name, "not_sure_below": NOT_SURE}

    def diffs(df, f=lambda im, p: im):
        paths = sorted(set(df.img_a) | set(df.img_b)); s = dict(zip(paths, score([f(load(p), p) for p in paths])))
        return np.array([s[x] - s[y] for x, y in zip(df.img_a, df.img_b)])

    # 1. calibration
    y_va, y_te = va.label.to_numpy(), te.label.to_numpy()
    hi = ((te.vote_frac > .7) | (te.vote_frac < .3)).to_numpy()
    Tt = float(fit_temperature(1 / (1 + np.exp(-diffs(va))), y_va)); res["temperature"] = round(Tt, 3)
    d_te = diffs(te); p = 1 / (1 + np.exp(-d_te / Tt)); conf = np.maximum(p, 1 - p); ok = (p > .5) == y_te.astype(bool)
    e, tab = ece(p, y_te); tab.to_csv(out / "reliability_bins.csv", index=False)
    plot_reliability(p, y_te, out / "reliability_final.png", title=f"Final model, test pairs (T={Tt:.2f}, ECE={e:.3f})")
    sure = conf >= NOT_SURE
    res["clean"] = dict(acc_all=round(float(ok.mean()), 4), acc_hi=round(float(ok[hi].mean()), 4), ece=round(e, 4),
                        not_sure_rate=round(float(1 - sure.mean()), 4), acc_when_sure=round(float(ok[sure].mean()), 4),
                        acc_when_not_sure=round(float(ok[~sure].mean()), 4),
                        not_sure_rate_hi=round(float(1 - sure[hi].mean()), 4), not_sure_rate_low_agree=round(float(1 - sure[~hi].mean()), 4))
    print(json.dumps(res, indent=1), flush=True)

    # 2. stress curves
    rows = []
    imgs = sorted(set(te.img_a) | set(te.img_b)); rng_imgs = random.Random(0).sample(imgs, min(400, len(imgs)))
    clean_s = score([load(q) for q in rng_imgs])
    for kind, (levels, f) in STRESS.items():
        for lv, s in enumerate(levels):
            d = diffs(te, lambda im, q: f(im, s, zlib.crc32(q.encode()) % 10_000)); pp = 1 / (1 + np.exp(-d / Tt)); c = np.maximum(pp, 1 - pp)
            okk = (pp > .5) == y_te.astype(bool)
            dmg = score([f(load(q), s, zlib.crc32(q.encode()) % 10_000) for q in rng_imgs])
            rows.append(dict(kind=kind, level=lv, strength=s, acc_hi=round(float(okk[hi].mean()), 4), acc_all=round(float(okk.mean()), 4),
                             not_sure_rate=round(float((c < NOT_SURE).mean()), 4),
                             clean_beats_damaged=round(float((clean_s > dmg).mean()), 4) if lv else None))
            print(rows[-1], flush=True)
    st = pd.DataFrame(rows); st.to_csv(out / "stress_curves.csv", index=False)

    # 3. OOD
    ood = {}
    for kind, prs in ood_pairs(np.random.default_rng(0)).items():
        sa, sb = score([x for x, _ in prs]), score([y for _, y in prs]); c = np.maximum(1 / (1 + np.exp(-(sa - sb) / Tt)), 1 / (1 + np.exp((sa - sb) / Tt)))
        ood[kind] = dict(n=len(prs), not_sure_rate=round(float((c < NOT_SURE).mean()), 4), mean_conf=round(float(c.mean()), 4))
    for kind, s in (("both_heavy_blur", 8), ("both_very_dark", .08)):
        f = STRESS["blur"][1] if kind == "both_heavy_blur" else STRESS["low_light"][1]
        d = diffs(te, lambda im, q: f(im, s, 0)); c = np.maximum(1 / (1 + np.exp(-d / Tt)), 1 / (1 + np.exp(d / Tt)))
        ood[kind] = dict(n=len(d), not_sure_rate=round(float((c < NOT_SURE).mean()), 4), mean_conf=round(float(c.mean()), 4))
    ood["in_domain_test_reference"] = dict(n=len(te), not_sure_rate=res["clean"]["not_sure_rate"], mean_conf=round(float(conf.mean()), 4))
    res["ood"] = ood; res["stress"] = rows
    json.dump(res, open(out / "stress_metrics.json", "w"), indent=1); print(json.dumps(ood, indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for kind, g in st.groupby("kind", sort=False):
        axs[0].plot(g.level, g.acc_hi, "o-", label=kind); axs[1].plot(g.level, g.not_sure_rate, "o-", label=kind)
        gg = g[g.level > 0]; axs[2].plot(gg.level, gg.clean_beats_damaged, "o-", label=kind)
    axs[0].set_title("Accuracy when both photos are damaged (hi-agree test)"); axs[0].set_ylabel("accuracy")
    axs[1].set_title('"Not sure" rate (both damaged)'); axs[1].set_ylabel("share of pairs")
    axs[2].set_title("Prefers photo over its own damaged copy"); axs[2].set_ylabel("share of photos")
    for ax in axs: ax.set_xlabel("damage strength level (0 = clean)"); ax.grid(alpha=.3); ax.set_xticks(range(5))
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "stress_curves.png", dpi=160)


if __name__ == "__main__":
    main()

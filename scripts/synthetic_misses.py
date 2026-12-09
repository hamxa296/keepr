"""Synthetic-miss test on private phone photos (laptop only): does the model prefer the clean shot
over a degraded copy of the same shot? Known ground truth, so near-ties can't blur the result.
Each photo is compared with one copy per degradation; reports per-degradation accuracy.

  python scripts/synthetic_misses.py --ckpt <best.pt> --roots <bursts root> ... [--out json]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402


def _motion(im, k):
    a = np.asarray(im, np.float32); out = np.zeros_like(a)
    for i in range(k):
        out += np.roll(a, i - k // 2, axis=1)
    return Image.fromarray((out / k).clip(0, 255).astype(np.uint8))


def _jpeg(im, q):
    import io
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")


def _noise(im, sd):
    a = np.asarray(im, np.float32) + np.random.default_rng(0).normal(0, sd, (im.size[1], im.size[0], 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


# strengths are for a 512-px short side
DEGRADE = {
    "motion_blur": lambda im: _motion(im, 15),
    "defocus": lambda im: im.filter(ImageFilter.GaussianBlur(4)),
    "dark": lambda im: ImageEnhance.Brightness(im).enhance(0.45),
    "overexposed": lambda im: ImageEnhance.Brightness(im).enhance(1.7),
    "jpeg_q10": lambda im: _jpeg(im, 10),
    "noise": lambda im: _noise(im, 25),
    "tilted_crop": lambda im: im.rotate(12, resample=Image.BICUBIC, expand=False),
}


def load(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    w, h = im.size; s = 512 / min(w, h)
    return im.resize((round(w * s), round(h * s)), Image.BICUBIC)


@torch.no_grad()
def run(m, paths, norm):
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm_stats(norm))])
    def sc(im):
        x = tf(im)[None]; return float((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2)
    hits = {k: [] for k in DEGRADE}
    for p in paths:
        im = load(p); s0 = sc(im)
        for k, f in DEGRADE.items():
            hits[k].append(s0 > sc(f(im)))
    res = {k: round(float(np.mean(v)), 3) for k, v in hits.items()}
    res["mean"] = round(float(np.mean(list(res.values()))), 3); res["photos"] = len(paths)
    return res


def photos(roots, n, seed=0):
    ps = sorted(str(f) for r in roots for f in Path(r).rglob("*") if f.suffix.lower() in (".jpg", ".jpeg"))
    random.Random(seed).shuffle(ps); return ps[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=120); ap.add_argument("--out")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    r = {"ckpt": Path(a.ckpt).name, **run(m, photos(a.roots, a.n), cfg["data"].get("norm", "imagenet"))}
    print(json.dumps(r, indent=1))
    if a.out: Path(a.out).write_text(json.dumps(r, indent=1))

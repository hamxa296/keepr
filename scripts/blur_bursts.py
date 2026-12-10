"""Real-blur burst test on the public Kaggle "Blur dataset" (kwentar/blur-dataset): each scene is shot
sharp (_S), defocused (_F) and motion-blurred (_M) with a real camera or phone. Each scene = a 3-shot
burst whose keeper is the sharp shot. Reports top-1, pairwise per blur type, and phone vs camera.

  python -m kaggle datasets download kwentar/blur-dataset -p <dir> --unzip
  python scripts/blur_bursts.py --root <dir>/blur_dataset_scaled --ckpt <best.pt> [--temp T] [--out json]
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402

PAT = re.compile(r"^(\d+)_(.+)_([SFM])\.(jpe?g|png)$", re.I)
PHONE = ("IPHONE", "HUAWEI", "XIAOMI", "SAMSUNG", "HONOR", "REDMI", "PHONE", "MI", "GALAXY", "NOKIA", "ONEPLUS")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--temp", type=float, default=None); ap.add_argument("--not-sure", type=float, default=0.6); ap.add_argument("--out")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm_stats(cfg["data"].get("norm", "imagenet")))])
    scenes = defaultdict(dict)
    for f in Path(a.root).rglob("*"):
        mt = PAT.match(f.name)
        if mt: scenes[(mt.group(1), mt.group(2))][mt.group(3).upper()] = f
    scenes = {k: v for k, v in scenes.items() if len(v) == 3}

    @torch.no_grad()
    def sc(p):
        x = tf(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))[None]
        return float((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2)

    T_ = a.temp or 1.0; rows = []
    for (i, dev), v in sorted(scenes.items()):
        s = {k: sc(p) for k, p in v.items()}
        o = sorted(s.values(), reverse=True)
        rows.append(dict(phone=any(t in dev.upper() for t in PHONE), top1=max(s, key=s.get) == "S",
                         vs_defocus=s["S"] > s["F"], vs_motion=s["S"] > s["M"],
                         sure=1 / (1 + np.exp(-(o[0] - o[1]) / T_)) >= a.not_sure))

    def agg(rs):
        if not rs: return None
        f = lambda k: round(float(np.mean([r[k] for r in rs])), 3)
        ans = [r for r in rs if r["sure"]]
        return dict(scenes=len(rs), top1=f("top1"), top1_chance=0.333, sharp_vs_defocus=f("vs_defocus"), sharp_vs_motion=f("vs_motion"),
                    pairwise=round(float(np.mean([r["vs_defocus"] for r in rs] + [r["vs_motion"] for r in rs])), 3),
                    answered=round(len(ans) / len(rs), 3), top1_when_answered=round(float(np.mean([r["top1"] for r in ans])), 3) if ans else None)

    out = {"ckpt": Path(a.ckpt).name, "temperature": T_, "all": agg(rows),
           "phone": agg([r for r in rows if r["phone"]]), "camera": agg([r for r in rows if not r["phone"]])}
    print(json.dumps(out, indent=1))
    if a.out: Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

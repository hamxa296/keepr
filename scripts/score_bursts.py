"""Score a hand-labelled burst set (shifted test). Layout: <root>/burst_NN[_candid]/ with the pick in best|candid*/ or renamed BEST_<name>.jpg (several = tie).
Folder whose pick subfolder name contains 'candid' is a candid burst, else posed. Prints aggregates only.
  python scripts/score_bursts.py --root <bursts> --ckpt <best.pt>
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.models import build_model
from keepr.data import build_transform

ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--ckpt"); ap.add_argument("--out")
a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
tf = build_transform(cfg["data"]["image_size"], False, cfg["data"].get("norm", "imagenet"))

@torch.no_grad()
def score(p):
    x = tf(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))[None]
    return float((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2)  # hflip TTA, as eval.tta

res = {"posed": [], "candid": []}
for d in sorted(Path(a.root).glob("burst_*")):
    subs = [s for s in d.iterdir() if s.is_dir()]
    tagged = [f for f in d.glob("*.jpg") if f.name.upper().startswith("BEST_")]  # dev layout: pick renamed in place
    picks = [f for s in subs for f in s.glob("*.jpg")] + tagged
    others = [f for f in d.glob("*.jpg") if f not in tagged]
    if not picks or not others: continue
    kind = "candid" if "candid" in d.name.lower() or any("candid" in s.name.lower() for s in subs) else "posed"
    sp = [score(f) for f in picks]; so = [score(f) for f in others]
    top1 = max(sp) > max(so)
    pairs = [x > y for x in sp for y in so]
    res[kind].append({"top1": top1, "pairs": pairs, "n": len(picks) + len(others)})

def agg(rs):
    pr = [p for r in rs for p in r["pairs"]]
    n = len(rs); k = len(rs) and sum(r["n"] for r in rs) / n
    chance = len(rs) and np.mean([1 / r["n"] for r in rs])
    # pairwise in both presentation orders: labels balanced, so macro F1 == accuracy
    return {"bursts": n, "top1": f"{sum(r['top1'] for r in rs)}/{n}", "top1_acc": round(sum(r['top1'] for r in rs)/max(n,1), 3),
            "top1_chance": round(float(chance), 3), "pairs": len(pr), "pairwise_acc": round(float(np.mean(pr)), 3) if pr else None}
out = {"ckpt": Path(a.ckpt).name, "val_acc_ckpt": ck.get("val_acc"), "all": agg(res["posed"] + res["candid"]),
       "posed": agg(res["posed"]), "candid": agg(res["candid"])}
print(json.dumps(out, indent=1))
if a.out: Path(a.out).write_text(json.dumps(out, indent=1))

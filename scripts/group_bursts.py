"""Group near-duplicate shots into burst folders (copies; originals untouched).

    python scripts/group_bursts.py --src <photo folder> --dst <out folder> [--gap 1.5 --sim 0.85 --min 2 --max-bursts 0]

Two consecutive shots (by EXIF time) are in one burst if taken <= gap seconds apart and their 8x8
colour layouts have cosine >= sim (same colour-layout idea as app bursts.ts). Singletons are dropped.
Output: <dst>/burst_01/, burst_02/, ... Then rename the best shot in each to BEST_<name> (see
docs/score_bursts_howto.md).
"""
import argparse, os, shutil
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def info(p):
    im = Image.open(p); ex = im.getexif(); sub = ex.get_ifd(0x8769)
    t = sub.get(36867) or ex.get(306); frac = str(sub.get(37521, "0")).strip() or "0"
    ts = datetime.strptime(t, "%Y:%m:%d %H:%M:%S").timestamp() + float("0." + frac) if t else os.path.getmtime(p)
    im.draft("RGB", (64, 64)); v = np.asarray(im.convert("RGB").resize((8, 8)), float)
    v = (v - v.mean((0, 1))) / (v.std((0, 1)) + 1e-6); v = v.ravel()
    return ts, v / np.linalg.norm(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--gap", type=float, default=1.5); ap.add_argument("--sim", type=float, default=0.85)
    ap.add_argument("--min", type=int, default=2); ap.add_argument("--max-bursts", type=int, default=0)
    a = ap.parse_args()
    rows = sorted((*info(p), p) for p in Path(a.src).rglob("*") if p.suffix.lower() in EXTS)
    groups = [[rows[0]]]
    for r in rows[1:]:
        q = groups[-1][-1]
        if r[0] - q[0] <= a.gap and float(r[1] @ q[1]) >= a.sim: groups[-1].append(r)
        else: groups.append([r])
    b = [g for g in groups if len(g) >= a.min]
    if a.max_bursts: b = sorted(sorted(b, key=len, reverse=True)[:a.max_bursts], key=lambda g: g[0][0])
    for i, g in enumerate(b, 1):
        d = Path(a.dst) / f"burst_{i:02d}"; d.mkdir(parents=True, exist_ok=True)
        for r in g: shutil.copy2(r[2], d)
    print(f"{len(b)} bursts, {sum(map(len, b))} photos -> {a.dst}")


if __name__ == "__main__":
    main()

"""Shifted phone-photo set tools (sheet row 22, docs/phone_set_protocol.md).

Three steps, all on CPU:

  # 1. Clean what friends sent: fix rotation, drop EXIF (GPS!), resize, rename.
  python scripts/phone_set.py prepare --src <folder of friend folders> --dst data/raw/shifted

  # 2. Make Label Studio tasks: every pair inside each series, left/right order randomised.
  python scripts/phone_set.py tasks --root data/raw/shifted --out data/shifted_tasks.json

  # 3. Turn the Label Studio JSON export into a pairs.csv-style file.
  python scripts/phone_set.py collect --export <label-studio-export.json> --out data/shifted_pairs.csv

Input layout for `prepare`: <src>/<contributor>/<series>/<photo>.jpg|jpeg|png|heic(if pillow-heif).
Output layout: <dst>/<contributor>_<series>/<NN>.jpg, plus <dst>/manifest.csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
LONG_SIDE = 1024  # app and model never need more; smaller files are easier to share privately


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.strip().lower()).strip("-") or "x"


def prepare(src: Path, dst: Path, long_side: int = LONG_SIDE) -> pd.DataFrame:
    from PIL import Image, ImageOps
    try:  # iPhone photos are HEIC
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    rows = []
    for person in sorted(p for p in src.iterdir() if p.is_dir()):
        for series in sorted(p for p in person.iterdir() if p.is_dir()):
            photos = sorted(f for f in series.iterdir() if f.suffix.lower() in EXTS)
            if len(photos) < 2:
                print(f"skip {series}: fewer than 2 photos")
                continue
            sid = f"{slug(person.name)}_{slug(series.name)}"
            out = dst / sid
            out.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(photos, 1):
                im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                im.thumbnail((long_side, long_side))
                name = f"{i:02d}.jpg"
                im.save(out / name, quality=92)  # saved without EXIF: no GPS, no device serial
                rows.append(dict(series_id=sid, contributor=slug(person.name), img=f"{sid}/{name}",
                                 original_name=f.name, n_in_series=len(photos)))
    man = pd.DataFrame(rows)
    dst.mkdir(parents=True, exist_ok=True)
    man.to_csv(dst / "manifest.csv", index=False)
    print(f"{man.series_id.nunique() if len(man) else 0} series, {len(man)} photos -> {dst}")
    return man


def make_tasks(root: Path, seed: int = 0, url_prefix: str = "/data/local-files/?d=shifted/") -> list[dict]:
    rng = random.Random(seed)
    tasks = []
    for series in sorted(p for p in root.iterdir() if p.is_dir()):
        photos = sorted(f.name for f in series.iterdir() if f.suffix.lower() in EXTS)
        for a, b in itertools.combinations(photos, 2):
            left_is_a = rng.random() < 0.5
            left, right = (a, b) if left_is_a else (b, a)
            tasks.append({"data": {
                "pair_id": f"{series.name}_{Path(a).stem}_{Path(b).stem}",
                "series_id": series.name,
                "img_a": f"shifted/{series.name}/{a}", "img_b": f"shifted/{series.name}/{b}",
                "left_is_a": left_is_a,
                "left": f"{url_prefix}{series.name}/{left}", "right": f"{url_prefix}{series.name}/{right}",
            }})
    rng.shuffle(tasks)  # raters don't see a whole series in a row
    return tasks


def collect(export: list[dict], agreement: float = 0.7) -> pd.DataFrame:
    """One row per pair, same columns as data/pairs.csv (docs/file_contracts.md) plus counts."""
    votes = defaultdict(lambda: dict(a=0, b=0, unsure=0, raters=set()))
    meta = {}
    for task in export:
        d = task["data"]
        meta[d["pair_id"]] = d
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            pick = next((r["value"]["choices"][0] for r in ann.get("result", [])
                         if r.get("from_name") == "pick"), None)
            if pick is None:
                continue
            v = votes[d["pair_id"]]
            v["raters"].add(ann.get("completed_by"))
            if pick == "Can't decide":
                v["unsure"] += 1
            elif (pick == "Left") == bool(d["left_is_a"]):
                v["a"] += 1
            else:
                v["b"] += 1
    rows = []
    for pid, v in votes.items():
        d = meta[pid]
        n = v["a"] + v["b"]
        # a "can't decide" vote counts half for each side, like a split vote
        frac = (v["a"] + 0.5 * v["unsure"]) / (n + v["unsure"])
        rows.append(dict(pair_id=pid, series_id=d["series_id"], img_a=d["img_a"], img_b=d["img_b"],
                         label=int(frac > 0.5), vote_frac=round(frac, 3), split="shifted",
                         n_votes=n + v["unsure"], n_unsure=v["unsure"], n_raters=len(v["raters"]),
                         high_agreement=bool(frac > agreement or frac < 1 - agreement)))
    df = pd.DataFrame(rows)
    # exact ties (frac == 0.5) carry no label; keep them for abstention analysis, flag them
    if len(df):
        df["tie"] = df["vote_frac"] == 0.5
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, default=Path("data/raw/shifted")); p.add_argument("--long-side", type=int, default=LONG_SIDE)
    t = sub.add_parser("tasks"); t.add_argument("--root", type=Path, default=Path("data/raw/shifted"))
    t.add_argument("--out", type=Path, default=Path("data/shifted_tasks.json")); t.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("collect"); c.add_argument("--export", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("data/shifted_pairs.csv"))
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.src, a.dst, a.long_side)
    elif a.cmd == "tasks":
        tasks = make_tasks(a.root, a.seed)
        a.out.write_text(json.dumps(tasks, indent=1))
        print(f"{len(tasks)} pair tasks -> {a.out}")
    else:
        df = collect(json.loads(a.export.read_text()))
        df.to_csv(a.out, index=False)
        print(f"{len(df)} pairs, {int(df['high_agreement'].sum()) if len(df) else 0} high-agreement -> {a.out}")


if __name__ == "__main__":
    main()

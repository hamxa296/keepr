"""Face check set (sheet row 36): sample ~200 Phototriage face crops and build a one-file
labelling page. A person answers 5 yes/no questions per face; the page downloads
data/face_check.csv (docs/file_contracts.md). Evaluation only: never trains or sets a threshold.

    python -m keepr.face_check --labels results/face_labels/face_labels.csv \
        --image-root $DATA --n 200 --out face_check.html

Then compare against the pseudo-labels with
    python -m keepr.face_check score --labels results/face_labels/face_labels.csv --check data/face_check.csv
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUESTIONS = [  # column, question shown, pseudo-label column it checks
    ("eyes_open", "Are the eyes open?", "eyes_open"),
    ("smile", "Is the person smiling?", "smile"),
    ("gaze_camera", "Looking at the camera (face turned to it)?", "gaze_camera"),
    ("sharp", "Is the face sharp (not blurry)?", "sharp"),
    ("occluded", "Is part of the face covered (hand, hair, glasses glare, object)?", None),
]


def find_image(root: Path, rel: str, index: dict) -> Path | None:
    p = root / rel
    if p.exists():
        return p
    return index.get(os.path.basename(rel))


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """At most one face per photo; over-sample the rarer pseudo-label (closed eyes, no smile,
    blurry) so each label has enough negatives to measure. Prevalence is therefore not natural;
    report balanced accuracy, not raw accuracy."""
    pt = df[df.dataset == "phototriage"].copy()
    pt["n_faces_in_photo"] = pt.groupby("img_path").face_id.transform("count")
    one = pt.sample(frac=1, random_state=seed).drop_duplicates("img_path")
    rare = one[(one.eyes_open == 0) | (one.smile == 0) | (one.sharp == 0) | (one.gaze_camera == 0)]
    k = min(len(rare), n // 2)
    pick = rare.sample(k, random_state=seed)
    rest = one.drop(pick.index)
    pick = pd.concat([pick, rest.sample(min(n - k, len(rest)), random_state=seed)])
    return pick.sample(frac=1, random_state=seed + 1)


def crops(img_path: Path, bbox: str, pad: float = 0.4, size: int = 256):
    from PIL import Image, ImageDraw, ImageOps
    im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    x, y, w, h = [float(v) for v in bbox.split(",")]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * pad)
    face = im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((size, size))
    ctx = im.copy()
    ImageDraw.Draw(ctx).rectangle([x, y, x + w, y + h], outline=(255, 60, 0), width=max(3, int(ctx.width / 200)))
    ctx.thumbnail((360, 360))
    return face, ctx


def b64(im, q=88) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Keepr face check</title>
<style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f4f4;color:#222}
#top{display:flex;gap:16px;align-items:center;padding:10px 18px;background:#333;color:#fff}
#top button{font-size:14px;padding:6px 12px}
#main{display:flex;gap:24px;padding:18px;align-items:flex-start}
#face{width:384px;height:384px;image-rendering:auto;border:1px solid #999;background:#000}
#ctx{max-width:360px;border:1px solid #999}
.q{padding:8px 12px;margin:6px 0;border-radius:6px;background:#fff;border:2px solid #ddd;font-size:17px}
.q.cur{border-color:#f47230}
.q b{display:inline-block;width:70px}
.cat button{margin:2px}
.cat button.on{background:#257de0;color:#fff}
small{color:#666}
</style></head><body>
<div id="top"><span id="pos"></span><span id="done"></span>
<button onclick="go(-1)">◀ back</button><button onclick="go(1)">next ▶</button>
<button onclick="dl()">Download face_check.csv</button>
<label>Your initials <input id="who" size="4" placeholder="then Enter"></label></div>
<div id="main"><div><img id="face"><br><small>The face, zoomed (orange box in the photo on the right).</small></div>
<div style="min-width:430px"><div id="qs"></div>
<div class="cat">Photo type: <span id="cats"></span></div>
<p><small><b>Keys:</b> Y = yes · N = no · U = can't tell · X = not a real face (skip) · ← → move between faces.<br>
Answers save in this browser automatically. Click <b>Download</b> at the end (or any time) and send the CSV.</small></p>
<img id="ctx"></div></div>
<script>
const FACES = __FACES__;
const QS = __QS__;
const CATS = ["portrait","group","selfie","other"];
const KEY = "keepr_face_check_v1";
let st = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = st._i || 0, q = 0;
document.getElementById("who").value = st._who || "";
document.getElementById("who").oninput = e => { st._who = e.target.value; save(); };
document.getElementById("who").onkeydown = e => { if (e.key === "Enter") e.target.blur(); };
function save(){ st._i = i; localStorage.setItem(KEY, JSON.stringify(st)); }
function rec(){ const f = FACES[i].face_id; st[f] = st[f] || {series_category: FACES[i].cat}; return st[f]; }
function nDone(){ return FACES.filter(f => st[f.face_id] && (st[f.face_id].not_face || QS.every(([c]) => c in st[f.face_id]))).length; }
function show(){
  const f = FACES[i], r = rec();
  document.getElementById("face").src = f.face; document.getElementById("ctx").src = f.ctx;
  document.getElementById("pos").textContent = `Face ${i+1} / ${FACES.length}`;
  document.getElementById("done").textContent = `${nDone()} done`;
  document.getElementById("qs").innerHTML = r.not_face ? '<div class="q cur">Marked: not a real face (press X again to undo)</div>' :
    QS.map(([c,t],k) => `<div class="q ${k==q?'cur':''}"><b>${c in r ? ({1:'YES',0:'NO','':'?'})[r[c]] : '—'}</b> ${t}</div>`).join("");
  document.getElementById("cats").innerHTML = CATS.map(c => `<button class="${r.series_category==c?'on':''}" onclick="setcat('${c}')">${c}</button>`).join("");
}
function setcat(c){ rec().series_category = c; save(); show(); }
function go(d){ i = Math.max(0, Math.min(FACES.length-1, i+d)); q = 0; save(); show(); }
function answer(v){
  const r = rec(); r[QS[q][0]] = v; save();
  if (q < QS.length-1) { q++; show(); } else if (i < FACES.length-1) go(1); else show();
}
document.onkeydown = e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k==="y") answer(1); else if (k==="n") answer(0); else if (k==="u") answer("");
  else if (k==="x") { const r = rec(); r.not_face = !r.not_face; save(); if (r.not_face) go(1); else show(); }
  else if (k==="arrowright") go(1); else if (k==="arrowleft") go(-1);
  else if (k==="arrowup") { q = Math.max(0,q-1); show(); } else if (k==="arrowdown") { q = Math.min(QS.length-1,q+1); show(); }
};
function dl(){
  const cols = ["face_id","series_category",...QS.map(x=>x[0]),"not_face","labeller"];
  const rows = [cols.join(",")];
  for (const f of FACES) { const r = st[f.face_id]; if (!r) continue;
    rows.push(cols.map(c => c==="face_id" ? f.face_id : c==="labeller" ? (st._who||"") : c==="not_face" ? (r.not_face?1:0) : (r[c] ?? "")).join(",")); }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n")+"\n"], {type:"text/csv"}));
  a.download = "face_check.csv"; a.click();
}
show();
</script></body></html>"""


def build(a) -> None:
    df = pd.read_csv(a.labels)
    root = Path(a.image_root)
    index = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            index.setdefault(f, Path(dp) / f)
    pick = sample(df, a.n + 20, a.seed)  # spares in case some images are missing
    faces, missing = [], 0
    for _, r in pick.iterrows():
        if len(faces) == a.n:
            break
        p = find_image(root, r.img_path, index)
        if p is None:
            missing += 1
            continue
        face, ctx = crops(p, r.bbox)
        faces.append(dict(face_id=r.face_id, cat="group" if r.n_faces_in_photo >= 3 else "portrait",
                          face=b64(face), ctx=b64(ctx, 80)))
    html = PAGE.replace("__FACES__", json.dumps(faces)).replace("__QS__", json.dumps([q[:2] for q in QUESTIONS]))
    Path(a.out).write_text(html, encoding="utf-8")
    ids = Path(a.out).with_suffix(".ids.csv")
    pick[pick.face_id.isin([f["face_id"] for f in faces])].to_csv(ids, index=False)
    print(f"{len(faces)} faces -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB); missing images: {missing}; ids -> {ids}")


def score(a) -> None:
    lab = pd.read_csv(a.labels)
    chk = pd.read_csv(a.check)
    chk = chk[chk.get("not_face", 0).fillna(0) != 1]
    m = chk.merge(lab, on="face_id", suffixes=("_human", "_pseudo"))
    print(f"{len(m)} faces checked (not-a-face removed: {len(pd.read_csv(a.check)) - len(chk)})")
    for col, _, pcol in QUESTIONS:
        if pcol is None:
            h = m[f"{col}"] if col in m else None
            if h is not None:
                print(f"{col:12s} human rate {pd.to_numeric(h, errors='coerce').mean():.2f} (no pseudo-label)")
            continue
        h = pd.to_numeric(m[f"{col}_human"], errors="coerce")
        p = pd.to_numeric(m[f"{pcol}_pseudo"], errors="coerce")
        ok = h.notna() & p.notna()
        h, p = h[ok].astype(int), p[ok].astype(int)
        if not len(h):
            continue
        tpr = (p[h == 1] == 1).mean() if (h == 1).any() else np.nan
        tnr = (p[h == 0] == 0).mean() if (h == 0).any() else np.nan
        print(f"{col:12s} n={len(h):3d}  acc {(h == p).mean():.3f}  balanced {np.nanmean([tpr, tnr]):.3f}  "
              f"(human yes {int(h.sum())}, no {int((h == 0).sum())})")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "score":
        ap = argparse.ArgumentParser()
        ap.add_argument("--labels", required=True); ap.add_argument("--check", required=True)
        score(ap.parse_args(argv[1:]))
        return
    if argv and argv[0] == "build":
        argv = argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="results/face_labels/face_labels.csv")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="face_check.html")
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()

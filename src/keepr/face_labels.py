"""Face pseudo-labels into data/face_labels.csv (tracker row 35, execution plan step 16; D17).

    python -m keepr.face_labels --pairs data/processed/pairs.csv --image-root $DATA \
        --cew <CEW dataset_B_FacialImages folder> --celeba <CelebA folder> --out data/face_labels.csv

First pass of the face-head labels in docs/planning/feasibility_checklist.md ("Face-head labels")
and configs/face_heads.yaml. MediaPipe FaceLandmarker (Tasks API, 478 landmarks, blendshapes and a
face transformation matrix) runs on every face it finds:

- ear        eye aspect ratio, mean of both eyes, from the 6-point eye landmarks
- yaw, pitch head pose in degrees from the transformation matrix
- blur_var   Laplacian variance of the face crop resized to 112x112 *before* measuring
- blink, smile_score  MediaPipe blendshapes (eyeBlink mean, mouthSmile mean), logged as extra columns

Thresholds are never set on the check set (data/face_check.csv). They come from labelled public data:
- eyes_open: EAR threshold fit on CEW faces (open vs closed), balanced accuracy, half/half split
  so the reported CEW accuracy is on faces the threshold was not fitted on.
- smile:     CelebA `Smiling` on CelebA rows; on Phototriage a smile_score threshold fit on CelebA.
- sharp:     blur_var threshold fit on CelebA `Blurry` (crops resized to 112 the same way).
- gaze_camera: |yaw| <= 20 and |pitch| <= 20 degrees, fixed before looking at any check data
  (no labelled gaze set is available; a heuristic, reported as one).
- eyeglasses: CelebA `Eyeglasses` on CelebA rows (the occlusion proxy); empty on Phototriage and CEW.

Writes the contract columns of docs/file_contracts.md plus `blink`, `smile_score`, `split`, and a
`<out>.report.txt` with the fitted thresholds and their accuracy on the held-out halves.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
             "float16/1/face_landmarker.task")
LEFT_EYE = [33, 160, 158, 133, 153, 144]     # p1..p6 (outer corner, top, top, inner corner, bottom, bottom)
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
CROP = 112
MAX_SIDE = 1280
GAZE_DEG = 20.0

_landmarker = None


def _get_landmarker(model_path):
    global _landmarker
    if _landmarker is None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path),
                                            output_face_blendshapes=True,
                                            output_facial_transformation_matrixes=True,
                                            num_faces=10, min_face_detection_confidence=0.5)
        _landmarker = (mp, vision.FaceLandmarker.create_from_options(opts))
    return _landmarker


def ear(pts: np.ndarray, idx: list[int]) -> float:
    p = pts[idx]
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]) + 1e-6))


def yaw_pitch(m: np.ndarray) -> tuple[float, float]:
    r = np.asarray(m)[:3, :3]
    r = r / (np.linalg.norm(r, axis=0, keepdims=True) + 1e-9)   # drop scale
    pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    yaw = np.degrees(np.arcsin(-np.clip(r[2, 0], -1, 1)))
    return float(yaw), float(pitch)


def blur_var(gray: np.ndarray, box) -> float:
    import cv2
    x, y, w, h = box
    crop = gray[max(y, 0):y + h, max(x, 0):x + w]
    if crop.size == 0:
        return float("nan")
    crop = cv2.resize(crop, (CROP, CROP), interpolation=cv2.INTER_AREA)   # fixed size BEFORE measuring
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def faces_in(args) -> list[dict]:
    """All faces in one image. args = (path, model_path, pad) -> list of per-face dicts."""
    path, model_path, pad = args
    import cv2
    img = cv2.imread(path)
    if img is None:
        return [{"error": "unreadable"}]
    if pad:  # tight face crops (CEW, CelebA): add a border so the detector sees some context
        p = pad * max(img.shape[:2]) // 100
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    mp, lm = _get_landmarker(model_path)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    H, W = img.shape[:2]
    out = []
    for i, marks in enumerate(res.face_landmarks):
        pts = np.array([[q.x * W, q.y * H] for q in marks])          # full-resolution pixels
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        box = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
        bs = {c.category_name: c.score for c in res.face_blendshapes[i]} if res.face_blendshapes else {}
        yaw, pitch = yaw_pitch(res.facial_transformation_matrixes[i]) if res.facial_transformation_matrixes else (np.nan, np.nan)
        out.append({"face_idx": i, "bbox": box, "ear": (ear(pts, LEFT_EYE) + ear(pts, RIGHT_EYE)) / 2,
                    "yaw": yaw, "pitch": pitch, "blur_var": blur_var(gray_full, box),
                    "blink": (bs.get("eyeBlinkLeft", np.nan) + bs.get("eyeBlinkRight", np.nan)) / 2,
                    "smile_score": (bs.get("mouthSmileLeft", np.nan) + bs.get("mouthSmileRight", np.nan)) / 2,
                    "face_px": float(box[2] * box[3]) ** 0.5})
    return out


def run_many(paths, model_path, pad, workers):
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for path, faces in zip(paths, ex.map(faces_in, [(p, model_path, pad) for p in paths], chunksize=16)):
            rows.append((path, faces))
    return rows


def fit_threshold(score: np.ndarray, y: np.ndarray, higher_is_pos: bool) -> tuple[float, float]:
    """Threshold maximising balanced accuracy. Returns (threshold, balanced accuracy on the fit data)."""
    s = score if higher_is_pos else -score
    best = (0.0, -1.0)
    for t in np.quantile(s, np.linspace(0.01, 0.99, 197)):
        pred = s >= t
        ba = 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())
        if ba > best[1]:
            best = (float(t), float(ba))
    return (best[0] if higher_is_pos else -best[0]), best[1]


def bal_acc(pred: np.ndarray, y: np.ndarray) -> float:
    return float(0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean()))


def fit_and_report(name, score, y, higher_is_pos, lines, seed=0):
    """Fit on a random half, report balanced accuracy on the other half, then refit on all."""
    ok = ~np.isnan(score)
    score, y = score[ok], y[ok].astype(int)
    rng = np.random.default_rng(seed)
    half = rng.random(len(y)) < 0.5
    t_half, _ = fit_threshold(score[half], y[half], higher_is_pos)
    pred = score[~half] >= t_half if higher_is_pos else score[~half] <= t_half
    held = bal_acc(pred, y[~half])
    t_all, fit_ba = fit_threshold(score, y, higher_is_pos)
    lines.append(f"{name:<34} n={len(y):<6} pos={y.mean():.3f}  threshold {t_all:.4f}  "
                 f"balanced acc held-out half {held:.3f} (fit {fit_ba:.3f})")
    return t_all


def first_face(rows, labels=None):
    """One row per image: the largest face (public face sets have one subject per image)."""
    out = []
    for path, faces in rows:
        faces = [f for f in faces if "error" not in f]
        if faces:
            f = max(faces, key=lambda f: f["face_px"])
            out.append({"img_path": path, **f, **(labels.get(path, {}) if labels else {})})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/processed/pairs.csv")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--cew", required=True, help="folder of CEW face images named closed_eye_* / open_eye_*")
    ap.add_argument("--celeba", required=True, help="folder holding list_attr_celeba.csv and img_align_celeba")
    ap.add_argument("--celeba-n", type=int, default=6000)
    ap.add_argument("--limit", type=int, default=None, help="Phototriage images, for a quick test")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--model", default="face_landmarker.task")
    ap.add_argument("--out", default="data/face_labels.csv")
    a = ap.parse_args(argv)
    if not os.path.exists(a.model):
        urllib.request.urlretrieve(MODEL_URL, a.model)
    t0 = time.time()
    lines = []

    # --- CEW: EAR (and blink) threshold for eyes open
    def eye_state(p):  # file or folder name says closed/open (CEW: closed_eye_*, ClosedFace/, OpenFace/)
        r = os.path.relpath(p, a.cew).lower()
        return 0.0 if "close" in r else (1.0 if "open" in r else None)
    cew = sorted(p for p in glob.glob(os.path.join(a.cew, "**", "*.*"), recursive=True)
                 if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) and eye_state(p) is not None)
    cew_y = {p: {"eyes_open": eye_state(p)} for p in cew}
    cdf = first_face(run_many(cew, a.model, 30, a.workers), cew_y)
    lines.append(f"CEW: {len(cew)} images, face found in {len(cdf)} ({len(cdf) / max(len(cew), 1):.3f})")

    # --- CelebA: smile, blur, eyeglasses
    attr_csv = glob.glob(os.path.join(a.celeba, "**", "list_attr_celeba.csv"), recursive=True)[0]
    attr = pd.read_csv(attr_csv)
    attr = attr.sample(n=min(a.celeba_n, len(attr)), random_state=0)
    img_dir = os.path.dirname(glob.glob(os.path.join(a.celeba, "**", "000001.jpg"), recursive=True)[0])
    paths = [os.path.join(img_dir, f) for f in attr.image_id]
    lab = {p: {"smile": float(r.Smiling == 1), "eyeglasses": int(r.Eyeglasses == 1), "blurry": int(r.Blurry == 1), "narrow": int(r.Narrow_Eyes == 1)}
           for p, r in zip(paths, attr.itertuples())}
    adf = first_face(run_many(paths, a.model, 30, a.workers), lab)
    lines.append(f"CelebA: {len(paths)} sampled, face found in {len(adf)} ({len(adf) / max(len(paths), 1):.3f})")
    eye = cdf[["ear", "blink", "eyes_open"]]
    if eye.eyes_open.nunique() < 2:  # this CEW copy has closed-eye faces only: CelebA faces without
        open_ = adf[adf.narrow == 0][["ear", "blink"]].assign(eyes_open=1.0)  # Narrow_Eyes stand in as "open"
        lines.append(f"CEW has one class only; {len(open_)} CelebA faces (Narrow_Eyes = 0) used as eyes-open examples")
        eye = pd.concat([eye, open_], ignore_index=True)
    t_ear = fit_and_report("eyes_open from EAR", eye.ear.to_numpy(), eye.eyes_open.to_numpy(), True, lines)
    t_blink = fit_and_report("eyes_open from 1-blink", 1 - eye.blink.to_numpy(), eye.eyes_open.to_numpy(), True, lines)
    t_smile = fit_and_report("smile from smile_score (CelebA)", adf.smile_score.to_numpy(), adf.smile.to_numpy(), True, lines)
    t_sharp = fit_and_report("sharp from blur_var (CelebA !Blurry)", adf.blur_var.to_numpy(), 1 - adf.blurry.to_numpy(), True, lines)
    for g in (0, 1):  # EAR is less reliable with glasses: log how the EAR rule behaves on each group
        sub = adf[adf.eyeglasses == g]
        lines.append(f"CelebA eyeglasses={g}: n={len(sub)}, share EAR>=thr (eyes open) {np.mean(sub.ear >= t_ear):.3f}")

    # --- Phototriage: every image in pairs.csv
    pairs = pd.read_csv(a.pairs, dtype={"pair_id": str})
    split_of = {}
    for s in ("test", "val", "train"):   # an image is in one split only; order just fixes ties
        part = pairs[pairs.split == s]
        split_of.update({p: s for p in pd.concat([part.img_a, part.img_b])})
    imgs = sorted(split_of)[: a.limit] if a.limit else sorted(split_of)
    prow = run_many([os.path.join(a.image_root, p) for p in imgs], a.model, 0, a.workers)
    rows, n_with = [], 0
    for rel, (_, faces) in zip(imgs, prow):
        faces = [f for f in faces if "error" not in f]
        n_with += bool(faces)
        for f in faces:
            rows.append({"face_id": f"pt_{os.path.splitext(rel)[0].replace('/', '_')}_{f['face_idx']}",
                         "img_path": rel, "dataset": "phototriage", "split": split_of[rel], **f})
    pdf = pd.DataFrame(rows)
    lines.append(f"Phototriage: {len(imgs)} images, {n_with} with >=1 face ({n_with / max(len(imgs), 1):.3f}), "
                 f"{len(pdf)} faces")

    cdf["dataset"], adf["dataset"] = "cew", "celeba"
    cdf["face_id"] = ["cew_" + os.path.splitext(os.path.basename(p))[0] for p in cdf.img_path]
    adf["face_id"] = ["celeba_" + os.path.splitext(os.path.basename(p))[0] for p in adf.img_path]
    cdf["img_path"] = [os.path.relpath(p, a.cew).replace(os.sep, "/") for p in cdf.img_path]
    adf["img_path"] = [os.path.relpath(p, img_dir).replace(os.sep, "/") for p in adf.img_path]
    for df in (pdf, cdf, adf):
        if not len(df):
            continue
        if "eyes_open" not in df:
            df["eyes_open"] = (df.ear >= t_ear).astype(float)  # pseudo-label (labels kept for CEW)
        if "smile" not in df:
            df["smile"] = (df.smile_score >= t_smile).astype(float)
        df["gaze_camera"] = ((df.yaw.abs() <= GAZE_DEG) & (df.pitch.abs() <= GAZE_DEG)).astype(float)
        df["sharp"] = (df.blur_var >= t_sharp).astype(float)
        if "eyeglasses" not in df:
            df["eyeglasses"] = pd.NA
        df["bbox"] = [",".join(map(str, b)) for b in df.bbox]
    cols = ["face_id", "img_path", "dataset", "bbox", "eyes_open", "ear", "smile", "yaw", "pitch", "gaze_camera",
            "blur_var", "sharp", "eyeglasses", "blink", "smile_score", "split"]
    out = pd.concat([d.reindex(columns=cols) for d in (pdf, cdf, adf) if len(d)], ignore_index=True)
    for c in ("ear", "yaw", "pitch", "blur_var", "blink", "smile_score"):
        out[c] = out[c].astype(float).round(4)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    if len(pdf):
        lines.append("Phototriage pseudo-label rates: " + ", ".join(
            f"{c} {pdf[c].mean():.3f}" for c in ("eyes_open", "smile", "gaze_camera", "sharp")))
    lines.append(f"thresholds: ear>={t_ear:.4f} (blink alt 1-blink>={t_blink:.4f}), smile_score>={t_smile:.4f}, "
                 f"blur_var>={t_sharp:.2f}, |yaw|,|pitch|<={GAZE_DEG}")
    lines.append(f"wrote {a.out}: {len(out)} rows, {time.time() - t0:.0f}s")
    rep = "\n".join(lines)
    open(a.out + ".report.txt", "w").write(rep + "\n")
    print(rep, flush=True)


if __name__ == "__main__":
    main()

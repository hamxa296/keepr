"""Our own face-state model (D37): one small CNN on a face crop -> eyes open, smiling, face covered.

Replaces the hand-set app rules (eye aspect ratio >= 0.204, smile blendshape >= 0.338, D20/D33) with a
trained net. Face finding (BlazeFace + FaceLandmarker mesh) and face-ID stay pretrained, fixed parts.

    python -m keepr.face_state all --cew <CEW folder> --celeba <CelebA folder> --image-root $DATA \
        --labels results/face_labels/face_labels.csv --check results/face_check/face_check.csv --out OUT

Steps (each also a sub-command): prep (mesh every training face, cut the crop the app cuts),
train, eval (held-out val + the 194 hand labels), export (ONNX FP32 + INT8 weights-only).

Crop (same in the app, app/lib/eyes.ts): square around the centre of the 478-point mesh box, side
1.1 x its longer edge, 112 px, GREYSCALE. Grey because the Kaggle CEW copy (the only closed-eye set) is
grey and CelebA is colour: with colour the net could learn "grey = closed".

Labels: eyes  CEW closed = 0, CelebA without Narrow_Eyes = 1 (CEW copy has no open faces, D17);
        smile CelebA Smiling;  covered: synthetic occluders pasted on the fly during training (hands,
        sunglasses, masks, random objects), so the label is exact; a covered region's own label is
        dropped (eyes under sunglasses are unknown). The hand-labelled check set never trains or sets
        a threshold: thresholds are fit on the training sets' held-out val split.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from keepr.face_labels import MODEL_URL, _get_landmarker

SIZE = 112
SIDE = 1.1
HEADS = ["eyes_open", "smile", "covered"]
L_EYE, R_EYE = [33, 133], [362, 263]
MOUTH = [61, 291, 13, 14]
MEAN, STD = 0.449, 0.226   # ImageNet mean/std averaged over RGB, for a grey input


# ------------------------------------------------------------------ crops
def crop_face(gray: np.ndarray, box) -> np.ndarray:
    """112-px grey crop: square on the mesh-box centre, side SIDE x longer edge, edges reflected."""
    import cv2
    x, y, w, h = box
    s = SIDE * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    k = SIZE / s
    M = np.float32([[k, 0, SIZE / 2 - k * cx], [0, k, SIZE / 2 - k * cy]])
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(gray, M, (SIZE, SIZE), flags=interp, borderMode=cv2.BORDER_REFLECT)


def _mesh_one(args):
    """(path, model, pad) -> (crop uint8 112x112, geo [eye_y, mouth_y, eye_x0, eye_x1] in 0..1) or None"""
    path, model, pad = args
    import cv2
    img = cv2.imread(path)
    if img is None:
        return None
    p = pad * max(img.shape[:2]) // 100
    big = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if p else img
    mp, lm = _get_landmarker(model)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    H, W = big.shape[:2]
    faces = [np.array([[q.x * W - p, q.y * H - p] for q in m]) for m in res.face_landmarks]
    pts = max(faces, key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]))
    return cut(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pts)


def cut(gray, pts):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    box = (x0, y0, x1 - x0, y1 - y0)
    c = crop_face(gray, box)
    s = SIDE * max(box[2], box[3])
    ox, oy = x0 + box[2] / 2 - s / 2, y0 + box[3] / 2 - s / 2
    rel = lambda i: (pts[i] - [ox, oy]) / s
    eyes = np.array([rel(i) for i in L_EYE + R_EYE])
    mouth = np.array([rel(i) for i in MOUTH])
    geo = np.array([eyes[:, 1].mean(), mouth[:, 1].mean(), eyes[:, 0].min(), eyes[:, 0].max()], np.float32)
    return c, geo


def prep(a) -> str:
    """Mesh CEW + a CelebA sample, save crops.npz (crops, geo, labels, source, split)."""
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "crops.npz")
    if os.path.exists(dst):
        return dst
    if not os.path.exists(a.model):
        urllib.request.urlretrieve(MODEL_URL, a.model)
    t0 = time.time()
    cew = sorted(p for p in glob.glob(os.path.join(a.cew, "**", "*.*"), recursive=True)
                 if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    cew_lab = [0.0 if "close" in os.path.relpath(p, a.cew).lower() else
               (1.0 if "open" in os.path.relpath(p, a.cew).lower() else -1.0) for p in cew]
    attr = pd.read_csv(glob.glob(os.path.join(a.celeba, "**", "list_attr_celeba.csv"), recursive=True)[0])
    attr = attr.sample(n=min(a.celeba_n, len(attr)), random_state=0)
    img_dir = os.path.dirname(glob.glob(os.path.join(a.celeba, "**", "000001.jpg"), recursive=True)[0])
    cel = [os.path.join(img_dir, f) for f in attr.image_id]
    paths = cew + cel
    lab = [(e, -1.0) for e in cew_lab] + [(1.0 if r.Narrow_Eyes != 1 else -1.0, float(r.Smiling == 1))
                                          for r in attr.itertuples()]
    src = [0] * len(cew) + [1] * len(cel)
    crops, geos, ys, ss, keep_paths = [], [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for path, y, s, r in zip(paths, lab, src, ex.map(_mesh_one, [(p, a.model, 30) for p in paths], chunksize=32)):
            if r is None:
                continue
            crops.append(r[0]); geos.append(r[1]); ys.append(y); ss.append(s); keep_paths.append(os.path.basename(path))
    if a.pt_pseudo and a.image_root:   # round 2 (D37b): real-photo faces with confident rule labels
        import cv2
        lab = pd.read_csv(a.labels)
        chk = pd.read_csv(a.check)
        bad_imgs = set(lab[lab.face_id.isin(chk.face_id)].img_path)   # never train on a check-set photo
        pt = lab[(lab.dataset == "phototriage") & ~lab.img_path.isin(bad_imgs)]
        n0 = len(ys)
        for r in pt.itertuples():
            e = 0.0 if r.ear < a.ear_closed else (1.0 if r.ear > a.ear_open else -1.0)
            sm = 1.0 if r.smile_score > 0.6 else (0.0 if r.smile_score < 0.1 else -1.0)
            if e < 0 and sm < 0:
                continue
            g = cv2.imread(os.path.join(a.image_root, r.img_path), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            crops.append(crop_face(g, [float(v) for v in r.bbox.split(",")]))
            geos.append(np.array([0.38, 0.72, 0.22, 0.78], np.float32))
            ys.append((e, sm)); ss.append(2); keep_paths.append(r.face_id)
        y2 = np.array(ys[n0:])
        msg = (f"prep: Phototriage pseudo-labelled faces {len(ys) - n0} (check-set photos excluded: {len(bad_imgs)}), "
               f"eyes closed {(y2[:, 0] == 0).sum()} open {(y2[:, 0] == 1).sum()}, smile {(y2[:, 1] == 1).sum()}/{(y2[:, 1] == 0).sum()}")
        print(msg, flush=True)
        open(os.path.join(a.out, "report.txt"), "a").write(msg + "\n")
    crops, geos, ys, ss = np.stack(crops), np.stack(geos), np.array(ys, np.float32), np.array(ss, np.int8)
    rng = np.random.default_rng(0)
    split = (rng.random(len(ys)) < 0.15).astype(np.int8)            # 1 = val
    np.savez_compressed(dst, crops=crops, geo=geos, y=ys, src=ss, split=split, name=np.array(keep_paths))
    msg = (f"prep: CEW {len(cew)} imgs, CelebA {len(cel)} imgs -> {len(ys)} faces meshed "
           f"({(ss == 0).sum()} CEW, {(ss == 1).sum()} CelebA), val {split.sum()}, {time.time() - t0:.0f}s")
    print(msg, flush=True)
    open(os.path.join(a.out, "report.txt"), "a").write(msg + "\n")
    return dst


# ------------------------------------------------------------------ occluders
def occlude(img: np.ndarray, geo, rng, other: np.ndarray):
    """Paste one synthetic occluder in place. Returns (img, covers_eyes, covers_mouth)."""
    import cv2
    out = img.copy()
    ey, my = geo[0] * SIZE, geo[1] * SIZE
    ex0, ex1 = geo[2] * SIZE, geo[3] * SIZE
    kind = rng.choice(["hand", "sunglasses", "mask", "object", "hand"])
    mask = np.zeros((SIZE, SIZE), np.uint8)
    if kind == "sunglasses":
        h = rng.uniform(0.10, 0.17) * SIZE
        r = (ex1 - ex0) / 4 + rng.uniform(2, 6)
        for cx in (ex0 + r * 0.9, ex1 - r * 0.9):
            cv2.ellipse(mask, (int(cx), int(ey)), (int(r), int(h)), 0, 0, 360, 255, -1)
        cv2.line(mask, (int(ex0 + r), int(ey)), (int(ex1 - r), int(ey)), 255, 3)
        tone = rng.uniform(0, 60)
        fill = np.full_like(img, tone)
        eyes, mouth = True, False
    elif kind == "mask":
        top = ey + rng.uniform(0.25, 0.45) * (my - ey)
        poly = np.array([[rng.uniform(0, 0.15) * SIZE, top], [rng.uniform(0.85, 1) * SIZE, top],
                         [rng.uniform(0.75, 0.95) * SIZE, SIZE], [rng.uniform(0.05, 0.25) * SIZE, SIZE]], np.int32)
        cv2.fillPoly(mask, [poly], 255)
        fill = np.full_like(img, rng.uniform(80, 255))
        fill = (fill + rng.normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
        eyes, mouth = False, True
    else:
        # hand: skin-like blob with finger bars; object: a patch of another photo; both over eyes or mouth
        target = rng.choice(["eyes", "mouth", "half"])
        cy = ey if target == "eyes" else (my if target == "mouth" else rng.uniform(0.3, 0.8) * SIZE)
        cx = rng.uniform(0.25, 0.75) * SIZE
        ax, ay = rng.uniform(0.25, 0.45) * SIZE, rng.uniform(0.15, 0.3) * SIZE
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), rng.uniform(-40, 40), 0, 360, 255, -1)
        if kind == "hand":
            for f in range(4):
                x = int(cx - ax * 0.6 + f * ax * 0.4)
                cv2.line(mask, (x, int(cy)), (x + int(rng.uniform(-8, 8)), int(cy - ay - rng.uniform(5, 25))),
                         255, int(rng.uniform(6, 10)))
            skin = img[int(min(my, SIZE - 1)), :].mean() if rng.random() < 0.5 else rng.uniform(90, 220)
            shade = np.linspace(-15, 15, SIZE)[None, :] * rng.choice([-1, 1])
            fill = (skin + shade + rng.normal(0, 4, (SIZE, SIZE))).clip(0, 255).astype(np.uint8)
        else:
            fill = np.roll(other, (int(rng.integers(SIZE)), int(rng.integers(SIZE))), (0, 1))
        m = mask > 0
        ys = np.where(m.any(1))[0]
        eyes = ys.size > 0 and ys.min() < ey + 4 and ys.max() > ey - 4 and m[:, int(max(ex0, 0)):int(min(ex1, SIZE - 1)) + 1].any()
        mouth = ys.size > 0 and ys.min() < my + 4 and ys.max() > my - 4
    soft = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255
    out = (out * (1 - soft) + fill * soft).astype(np.uint8)
    return out, bool(eyes), bool(mouth)


def augment(img: np.ndarray, rng) -> np.ndarray:
    import cv2
    if rng.random() < 0.5:
        img = img[:, ::-1]
    ang, sc = rng.uniform(-12, 12), rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((SIZE / 2 + rng.uniform(-4, 4), SIZE / 2 + rng.uniform(-4, 4)), ang, sc)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.4:   # low-res faces, like small faces in real photos and the 100-px CEW set
        s = int(rng.uniform(24, 80))
        img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (SIZE, SIZE))
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.8))
    img = img.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
    if rng.random() < 0.3:
        img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
    img = img + rng.normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ model
def build_model(pretrained=True):
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(HEADS))
    return m


def export_module(m):
    """Export wrapper: grey 0..1 input [N,1,112,112] -> probabilities [N,3]."""
    import torch

    class W(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            x = ((x - MEAN) / STD).repeat(1, 3, 1, 1)
            return torch.sigmoid(self.net(x))
    return W(m).eval()


class FaceSet:
    def __init__(self, crops, geo, y, train: bool, p_occ: float, seed: int):
        self.c, self.g, self.y, self.train, self.p_occ = crops, geo, y, train, p_occ
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        import torch
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img, y = self.c[i], self.y[i].copy()
        occ = 0.0
        if rng.random() < self.p_occ:
            img, ce, cm = occlude(img, self.g[i], rng, self.c[rng.integers(len(self.c))])
            occ = 1.0
            if ce:
                y[0] = -1
            if cm:
                y[1] = -1
        if self.train:
            img = augment(img, rng)
        x = torch.from_numpy(img.astype(np.float32) / 255)[None]
        return x, torch.tensor([y[0], y[1], occ], dtype=torch.float32)


def masked_bce(logits, t, w_closed):
    import torch.nn.functional as F
    ok = t >= 0
    w = ok.float()
    w[:, 0] = w[:, 0] * (1 + (w_closed - 1) * (t[:, 0] == 0).float())   # up-weight the rare closed eyes
    loss = F.binary_cross_entropy_with_logits(logits, t.clamp(min=0), weight=w, reduction="sum")
    return loss / w.sum().clamp(min=1)


def predict(model, x_u8: np.ndarray, device, bs=512):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(x_u8), bs):
            x = torch.from_numpy(x_u8[i:i + bs].astype(np.float32) / 255)[:, None].to(device)
            x = ((x - MEAN) / STD).repeat(1, 3, 1, 1)
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(out)


def bal_acc(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, int)
    return float(0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean()))


def fit_thr(p, y):
    best = (0.5, -1)
    for t in np.linspace(0.02, 0.98, 97):
        b = bal_acc(p >= t, y)
        if b > best[1]:
            best = (float(t), b)
    return best


def val_arrays(d, seed=1):
    """Fixed val set: every val face clean once, plus an occluded copy (fixed seed) for the covered head."""
    v = d["split"] == 1
    c, g, y = d["crops"][v], d["geo"][v], d["y"][v]
    rng = np.random.default_rng(seed)
    occ, yo = [], []
    for i in range(len(c)):
        img, ce, cm = occlude(c[i], g[i], rng, c[rng.integers(len(c))])
        occ.append(img)
        yo.append([-1 if ce else y[i][0], -1 if cm else y[i][1]])
    X = np.concatenate([c, np.stack(occ)])
    Y = np.concatenate([np.c_[y, np.zeros(len(y))], np.c_[np.array(yo, np.float32), np.ones(len(y))]])
    return X, Y


def val_scores(P, Y, thr=None):
    r = {}
    for k, h in enumerate(HEADS):
        ok = Y[:, k] >= 0
        t = thr[h] if thr else fit_thr(P[ok, k], Y[ok, k])[0]
        r[h] = {"n": int(ok.sum()), "thr": t, "acc": float(((P[ok, k] >= t) == Y[ok, k]).mean()),
                "bal_acc": bal_acc(P[ok, k] >= t, Y[ok, k])}
    return r


def train(a):
    import torch
    torch.manual_seed(a.seed)
    d = dict(np.load(os.path.join(a.out, "crops.npz")))
    tr = d["split"] == 0
    # CEW (closed eyes) and the real-photo faces (src 2) are small: show them 4x as often
    idx = np.where(tr)[0]
    idx = np.concatenate([idx] + [idx[d["src"][idx] != 1]] * 3)
    ds = FaceSet(d["crops"][idx], d["geo"][idx], d["y"][idx], True, a.p_occ, a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=False)
    Xv, Yv = val_arrays(d)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    yt = ds.y[:, 0]
    w_closed = float(min(10.0, (yt == 1).sum() / max((yt == 0).sum(), 1)))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best, log = -1, []
    for ep in range(a.epochs):
        ds.epoch = ep
        m.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, t in dl:
            x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
            x = ((x - MEAN) / STD).repeat(1, 3, 1, 1)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = m(x)
            loss = masked_bce(logits.float(), t, w_closed)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot, n = tot + loss.item() * len(x), n + len(x)
        m.eval()
        r = val_scores(predict(m, Xv, dev), Yv)
        mean_ba = float(np.nanmean([r[h]["bal_acc"] for h in HEADS]))
        line = (f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f} val bal_acc " +
                " ".join(f"{h} {r[h]['bal_acc']:.3f}" for h in HEADS) + f" mean {mean_ba:.3f} ({time.time() - t0:.0f}s)")
        print(line, flush=True)
        log.append(line)
        if ep == 0 or mean_ba > best:
            best = mean_ba
            torch.save(m.state_dict(), os.path.join(a.out, "best.pt"))
    open(os.path.join(a.out, "report.txt"), "a").write(
        f"train: {len(ds)} samples/epoch (CEW x4), w_closed {w_closed:.2f}, p_occ {a.p_occ}, lr {a.lr}, bs {a.bs}\n"
        + "\n".join(log) + "\n")


def evaluate(a):
    """Val (thresholds fit here) + the hand-labelled check set (never fit on), vs the D20 rules."""
    import cv2
    import torch
    d = dict(np.load(os.path.join(a.out, "crops.npz")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(False)
    m.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location="cpu"))
    m = m.to(dev).eval()
    Xv, Yv = val_arrays(d)
    Pv = predict(m, Xv, dev)
    val = val_scores(Pv, Yv)
    thr = {h: val[h]["thr"] for h in HEADS}
    src_v = np.concatenate([d["src"][d["split"] == 1]] * 2)
    lines = ["VAL (held-out 15% of CEW + CelebA; covered = same faces with a fixed-seed occluder; thresholds fit here)"]
    for h in HEADS:
        lines.append(f"  {h:<10} n={val[h]['n']:<6} thr {val[h]['thr']:.2f}  acc {val[h]['acc']:.3f}  bal_acc {val[h]['bal_acc']:.3f}")
    ok = (Yv[:, 0] >= 0) & (Yv[:, 2] == 0)
    for s, name in ((0, "CEW"), (1, "CelebA"), (2, "Phototriage pseudo")):
        sel = ok & (src_v == s)
        if sel.any():
            lines.append(f"  eyes on clean {name}: acc {((Pv[sel, 0] >= thr['eyes_open']) == Yv[sel, 0]).mean():.3f} (n={sel.sum()})")

    # check set: Phototriage faces, crops cut from the mesh box in face_labels.csv, labels by hand (D30)
    lab = pd.read_csv(a.labels)
    chk = pd.read_csv(a.check)
    chk = chk[chk.not_face != 1].merge(lab, on="face_id", suffixes=("", "_rule"))
    crops = []
    for r in chk.itertuples():
        g = cv2.imread(os.path.join(a.image_root, r.img_path), cv2.IMREAD_GRAYSCALE)
        crops.append(crop_face(g, [float(v) for v in r.bbox.split(",")]))
    Pc = predict(m, np.stack(crops), dev)
    rows = {}
    lines.append(f"\nCHECK SET (hand labels, n={len(chk)}, Phototriage faces, never used to fit)")
    for k, (h, col, rule) in enumerate([("eyes_open", "eyes_open", "eyes_open_rule"), ("smile", "smile", "smile_rule"),
                                        ("covered", "occluded", None)]):
        y = chk[col].to_numpy().astype(int)
        pred = Pc[:, k] >= thr[h]
        rp = chk[rule].to_numpy() >= 0.5 if rule else np.zeros(len(y), bool)   # the rules never flag covered
        rows[h] = {"n": len(y), "pos_rate": float(y.mean()),
                   "model_acc": float((pred == y).mean()), "model_bal_acc": bal_acc(pred, y),
                   "rule_acc": float((rp == y).mean()), "rule_bal_acc": bal_acc(rp, y),
                   "model_auc": auc(Pc[:, k], y)}
        lines.append(f"  {h:<10} pos {y.mean():.2f}  model acc {rows[h]['model_acc']:.3f} bal {rows[h]['model_bal_acc']:.3f} "
                     f"AUC {rows[h]['model_auc']:.3f} | rule acc {rows[h]['rule_acc']:.3f} bal {rows[h]['rule_bal_acc']:.3f}")
    json.dump({"thresholds": thr, "val": val, "check": rows}, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    pd.DataFrame({"face_id": chk.face_id, **{f"p_{h}": Pc[:, k] for k, h in enumerate(HEADS)}}).to_csv(
        os.path.join(a.out, "check_preds.csv"), index=False)
    rep = "\n".join(lines)
    print(rep, flush=True)
    open(os.path.join(a.out, "report.txt"), "a").write(rep + "\n")


def auc(p, y):
    y = np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def export(a):
    import torch
    from keepr.export import quantize_weights_only
    m = build_model(False)
    m.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location="cpu"))
    w = export_module(m.eval())
    fp32 = os.path.join(a.out, "face_state_fp32.onnx")
    int8 = os.path.join(a.out, "face_state_int8.onnx")
    x = torch.rand(2, 1, SIZE, SIZE)
    torch.onnx.export(w, x, fp32, input_names=["face"], output_names=["probs"], opset_version=17,
                      dynamic_axes={"face": {0: "n"}, "probs": {0: "n"}}, dynamo=False)
    from pathlib import Path
    from keepr.export import quantize_dynamic
    quantize_weights_only(Path(fp32), Path(int8))
    dyn = os.path.join(a.out, "face_state_int8_dynamic.onnx")
    quantize_dynamic(Path(fp32), Path(dyn))
    import onnxruntime as ort
    xs = np.random.default_rng(0).random((16, 1, SIZE, SIZE), dtype=np.float32)
    ref = w(torch.from_numpy(xs)).detach().numpy()
    diff = {}
    for f in (fp32, int8, dyn):
        s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
        diff[os.path.basename(f)] = float(np.abs(s.run(None, {"face": xs})[0] - ref).max())
    met = json.load(open(os.path.join(a.out, "metrics.json")))
    # ship the smallest file whose outputs stay within 0.02 of torch (round 1: weights-only INT8 was off by 0.14)
    ship = next((f for f in (int8, dyn) if diff[os.path.basename(f)] <= 0.02), fp32)
    int8 = ship
    meta = {"size": SIZE, "side": SIDE, "grey": True, "heads": HEADS, "thresholds": met["thresholds"],
            "file": os.path.basename(int8), "params": sum(p.numel() for p in m.parameters()),
            "bytes": os.path.getsize(int8), "max_abs_diff": diff}
    json.dump(meta, open(os.path.join(a.out, "face_state.json"), "w"), indent=1)
    line = f"export: {meta['params']} params, int8 {meta['bytes'] / 1e6:.2f} MB, max |diff| vs torch {diff}"
    print(line, flush=True)
    open(os.path.join(a.out, "report.txt"), "a").write(line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "train", "eval", "export", "all"])
    ap.add_argument("--cew")
    ap.add_argument("--celeba")
    ap.add_argument("--celeba-n", type=int, default=24000)
    ap.add_argument("--image-root")
    ap.add_argument("--labels", default="results/face_labels/face_labels.csv")
    ap.add_argument("--check", default="results/face_check/face_check.csv")
    ap.add_argument("--model", default="face_landmarker.task")
    ap.add_argument("--out", default="outputs/face_state")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--p-occ", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--pt-pseudo", action="store_true", help="add Phototriage faces with confident rule labels")
    ap.add_argument("--ear-closed", type=float, default=0.16)
    ap.add_argument("--ear-open", type=float, default=0.26)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.step in ("prep", "all"):
        prep(a)
    if a.step in ("train", "all"):
        train(a)
    if a.step in ("eval", "all"):
        evaluate(a)
    if a.step in ("export", "all"):
        export(a)


if __name__ == "__main__":
    main()

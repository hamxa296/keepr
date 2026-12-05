"""Training loop: Bradley-Terry BCE on human pairs, optional VLM distillation and face loss.

Usage (repo root):
    python -m keepr.train --config configs/baseline_effb0.yaml \
        --set data.image_root=/kaggle/input/phototriage-256 data.limit=200 train.epochs=2

Writes to <output_dir>/<run_name>/: last.pt (resumable), best.pt (by val pair accuracy),
preds/<run_name>_val.csv and _test.csv (docs/file_contracts.md), log.csv, config.yaml.
Re-running the same command resumes from last.pt, so a Kaggle session that hits 12 h can continue.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from keepr.data import ImageDataset, PairDataset, load_pairs, norm_stats
from keepr.models import build_model


def parse_value(v: str):
    return yaml.safe_load(v)


def load_config(path: str, overrides: list[str]) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = parse_value(val)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(df, cfg, train: bool, device: torch.device) -> DataLoader:
    d = cfg["data"]
    ds = PairDataset(df, d["image_root"], d.get("image_size", 224), train=train,
                     pair_aug=d.get("pair_aug", "independent"), norm=d.get("norm", "imagenet"))
    g = torch.Generator().manual_seed(cfg.get("seed", 0))
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train, generator=g,
                      num_workers=d.get("num_workers", 2), pin_memory=device.type == "cuda",
                      drop_last=train and len(ds) > cfg["train"]["batch_size"],
                      persistent_workers=d.get("num_workers", 2) > 0)


def param_groups(model, t: dict):
    """Gentler fine-tuning (D16). train.freeze_stages=N freezes the stem and the first N backbone
    stages (timm EfficientNet: conv_stem, bn1, blocks[0..6]). train.backbone_lr sets a lower lr for
    the backbone; the head keeps train.lr. Defaults (0, = lr) reproduce the D5 baseline exactly."""
    bb = model.scorer.backbone
    n = int(t.get("freeze_stages", 0) or 0)
    if n > 0:
        frozen = [getattr(bb, "conv_stem", None), getattr(bb, "bn1", None)] + list(bb.blocks[:n])
        for mod in frozen:
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)
    lr = float(t["lr"])
    blr = float(t.get("backbone_lr") or lr)
    bb_params = [p for p in bb.parameters() if p.requires_grad]
    head_params = [p for p in model.scorer.head.parameters() if p.requires_grad]
    n_frozen = sum(p.numel() for p in bb.parameters() if not p.requires_grad)
    print(f"optim: lr={lr} backbone_lr={blr} freeze_stages={n} frozen_params={n_frozen}", flush=True)
    return [{"params": bb_params, "lr": blr}, {"params": head_params, "lr": lr}], [blr, lr]


def pair_loss(logit, label, vote, soft: bool):
    """BCE on sigmoid(sA - sB). soft=True uses the vote fraction as the target."""
    return F.binary_cross_entropy_with_logits(logit.float(), vote if soft else label)


def distill_loss(logit, p_teacher, weight):
    """Confidence-weighted distillation: mean over the batch of w * BCE(sigmoid(sA - sB), p_teacher).
    Pairs without a usable teacher label have w = 0 and contribute nothing."""
    bce = F.binary_cross_entropy_with_logits(logit.float(), p_teacher, reduction="none")
    return (weight * bce).mean()


def load_distill_targets(train_df, dcfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher probability and weight for every train row (same order as train_df)."""
    from keepr.teacher import load_teacher
    t = load_teacher(dcfg["teacher_csv"], dcfg.get("min_conf", 0.0), dcfg.get("min_mass", 0.0),
                     float(dcfg.get("temperature", 1.0)), dcfg.get("weighting", "entropy"))
    m = train_df[["pair_id"]].merge(t, on="pair_id", how="left")
    p = m["p_teacher"].fillna(0.5).to_numpy(np.float32)
    w = m["weight"].fillna(0.0).to_numpy(np.float32)
    print(f"distill: teacher {dcfg['teacher_csv']}, lambda={dcfg.get('lambda', 0.5)}, "
          f"weighting={dcfg.get('weighting', 'entropy')}, T={dcfg.get('temperature', 1.0)}, "
          f"min_conf={dcfg.get('min_conf', 0.0)}: {int((w > 0).sum())}/{len(w)} train pairs have a "
          f"teacher label (mean weight {w[w > 0].mean() if (w > 0).any() else 0:.3f})", flush=True)
    if not (w > 0).any():
        raise SystemExit("distillation is on but no train pair has a usable teacher label")
    return torch.from_numpy(p), torch.from_numpy(w)


def kd_state(kd) -> dict:
    """Projector + standardiser weights only; the frozen teachers are rebuilt from their names."""
    return {k: v for k, v in kd.state_dict().items() if not k.startswith("teachers.")}


def kd_pretrain(model, kd, train_df, cfg, device, amp, out_dir) -> None:
    """Stage 1 (D25): feature distillation only, on every train-split photo, no labels."""
    d, kc = cfg["data"], cfg["train"]["feat_kd"]
    paths = sorted(set(train_df.img_a) | set(train_df.img_b))
    for pat in kc.get("extra_images") or []:  # unlabelled photos, e.g. the official test split (no labels)
        import glob as _glob
        extra = sorted(_glob.glob(os.path.join(d["image_root"], pat), recursive=True))
        print(f"kd_pretrain: +{len(extra)} unlabelled photos from {pat}", flush=True)
        paths += extra
    ds = ImageDataset(paths, d["image_root"], d.get("image_size", 224), d.get("norm", "imagenet"),
                      tuple(kc.get("pretrain_scale", (0.35, 1.0))))
    g = torch.Generator().manual_seed(cfg.get("seed", 0))
    dl = DataLoader(ds, batch_size=int(kc.get("pretrain_batch", 64)), shuffle=True, generator=g, drop_last=True,
                    num_workers=d.get("num_workers", 2), pin_memory=device.type == "cuda",
                    persistent_workers=d.get("num_workers", 2) > 0)
    ep = int(kc["pretrain_epochs"])
    params = [p for p in model.scorer.backbone.parameters() if p.requires_grad] + kd.trainable()
    lr = float(kc.get("pretrain_lr", 5e-4))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(cfg["train"].get("weight_decay", 1e-2)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * len(dl), pct_start=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    print(f"kd_pretrain: {len(paths)} photos, {ep} epochs, lr {lr}, batch {dl.batch_size}", flush=True)
    model.train(); kd.train()
    for e in range(ep):
        t0, tot, per_tot, n = time.time(), 0.0, None, 0
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                f = model.scorer.backbone(x)
            loss, per = kd.loss(x, f)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); n += len(x)
            per_tot = [a + b * len(x) for a, b in zip(per_tot or [0.0] * len(per), per)]
        print(f"kd_pretrain epoch {e} loss {tot / n:.4f} per-teacher "
              f"{[round(v / n, 4) for v in per_tot]} {time.time() - t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "kd": kd_state(kd)}, os.path.join(out_dir, "kd_pretrain.pt"))


@torch.no_grad()
def predict(model, loader, device, amp: bool, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """tta=True (eval.tta, D25): logit = mean over {as shown, both photos mirrored}. The app can do the
    same with two forward passes per photo."""
    model.eval()
    logits, idx = [], []
    for a, b, _, _, i in loader:
        a, b = a.to(device, non_blocking=True), b.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(a, b)
            if tta:
                out = (out.float() + model(torch.flip(a, dims=[3]), torch.flip(b, dims=[3])).float()) / 2
        logits.append(out.float().cpu())
        idx.append(i)
    return torch.cat(logits).numpy(), torch.cat(idx).numpy()


def write_preds(df, logits, idx, path):
    out = df.iloc[idx][["pair_id", "label"]].copy()
    out["p_a"] = 1 / (1 + np.exp(-logits))
    out["vote_frac"] = df.iloc[idx]["vote_frac"].values if "vote_frac" in df else out["label"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out[["pair_id", "p_a", "label", "vote_frac"]].to_csv(path, index=False)
    return float(((out["p_a"] > 0.5).astype(int) == out["label"]).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.epochs=2")
    ap.add_argument("--predict-from", help="skip training: copy this best.pt into the run folder and only write "
                                           "val/test predictions (D27: re-evaluate committed checkpoints)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    run = cfg["run_name"]
    out_dir = os.path.join(cfg.get("output_dir", "outputs"), run)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    seed_everything(cfg.get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and cfg["train"].get("amp", True)  # T4: fp16 autocast + GradScaler, no bf16
    print(f"run={run} device={device} "
          f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else '-'} amp={amp}", flush=True)

    d, t = cfg["data"], cfg["train"]
    limit = d.get("limit")
    train_df = load_pairs(d["pairs_csv"], "train", limit, cfg.get("seed", 0))
    val_df = load_pairs(d["pairs_csv"], "val", limit and max(limit // 4, 1), cfg.get("seed", 0))
    print(f"pairs: train={len(train_df)} val={len(val_df)}", flush=True)
    train_dl = make_loader(train_df, cfg, True, device)
    val_dl = make_loader(val_df, cfg, False, device)

    model = build_model(cfg).to(device)
    if args.predict_from:
        shutil.copyfile(args.predict_from, os.path.join(out_dir, "best.pt"))
        t = {**t, "epochs": 0}  # empty training loop; the final block loads best.pt and predicts
    kc = t.get("feat_kd") or {}
    kd = None
    if kc.get("teachers"):
        from keepr.feat_kd import FeatKD
        kd = FeatKD(kc, model.scorer.num_features, *norm_stats(d.get("norm", "imagenet"))).to(device)
        pre_path = os.path.join(out_dir, "kd_pretrain.pt")
        if int(kc.get("pretrain_epochs", 0) or 0) > 0 and not args.predict_from and not os.path.exists(os.path.join(out_dir, "last.pt")):
            if os.path.exists(pre_path):
                ck = torch.load(pre_path, map_location=device, weights_only=False)
                model.load_state_dict(ck["model"]); kd.load_state_dict(ck["kd"], strict=False)
                print(f"loaded {pre_path}", flush=True)
            else:
                kd_pretrain(model, kd, train_df, cfg, device, amp, out_dir)
    groups, max_lrs = param_groups(model, t)
    if kd is not None:
        groups.append({"params": kd.trainable(), "lr": float(t["lr"])})
        max_lrs.append(float(t["lr"]))
    opt = torch.optim.AdamW(groups, weight_decay=float(t.get("weight_decay", 1e-2)))
    steps = max(t["epochs"] * max(len(train_dl), 1), 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=steps,
                                                pct_start=t.get("warmup_frac", 0.05))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, best_acc = 0, -1.0
    last_path, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck.get("steps", steps) != steps:
            raise SystemExit(f"{last_path} was trained with a different epochs/batch/data setting; "
                             "use a new run_name or delete it")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if kd is not None and "kd" in ck:
            kd.load_state_dict(ck["kd"], strict=False)
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
        print(f"resumed from epoch {ck['epoch']} (best val acc {best_acc:.4f})", flush=True)

    log_path = os.path.join(out_dir, "log.csv")
    tta = bool(cfg.get("eval", {}).get("tta", False))
    soft = t.get("soft_labels", False)
    dcfg = t.get("distill") or {}
    distill_on = bool(dcfg.get("teacher_csv"))
    if distill_on:
        p_teach, w_teach = load_distill_targets(train_df, dcfg)
        lam = float(dcfg.get("lambda", 0.5))
    lam_feat = float(kc.get("lambda", 1.0)) if kd is not None else 0.0
    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        if kd is not None:
            kd.train()
        t0, tot, tot_kd, tot_fkd, n = time.time(), 0.0, 0.0, 0.0, 0
        for a, b, y, v, i in train_dl:
            a, b = a.to(device, non_blocking=True), b.to(device, non_blocking=True)
            y, v = y.to(device), v.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logit, feats = model(a, b, return_feats=True)
            loss = pair_loss(logit, y, v, soft)
            if lam_feat > 0:  # feature distillation on both photos of every pair (D25)
                fkd, _ = kd.loss(torch.cat([a, b]), feats)
                loss = loss + lam_feat * fkd
                tot_fkd += fkd.item() * len(y)
            if distill_on:  # L = L_human + lambda * L_distill (roadmap, Method)
                kd = distill_loss(logit, p_teach[i].to(device), w_teach[i].to(device))
                loss = loss + lam * kd
                tot_kd += kd.item() * len(y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y); n += len(y)

        logits, idx = predict(model, val_dl, device, amp, tta)
        val_acc = write_preds(val_df, logits, idx, os.path.join(out_dir, "preds", f"{run}_val.csv"))
        vf = val_df.iloc[idx]["vote_frac"].to_numpy()
        hi = (vf > 0.7) | (vf < 0.3)
        val_hi = float(((logits > 0) == val_df.iloc[idx]["label"].to_numpy().astype(bool))[hi].mean()) if hi.any() else float("nan")
        val_loss = F.binary_cross_entropy_with_logits(
            torch.tensor(logits), torch.tensor(val_df.iloc[idx]["label"].values, dtype=torch.float32)).item()
        dt = time.time() - t0
        kd_msg = f" distill_loss {tot_kd / max(n, 1):.4f}" if distill_on else ""
        kd_msg += f" feat_kd_loss {tot_fkd / max(n, 1):.4f}" if lam_feat > 0 else ""
        print(f"epoch {epoch} train_loss {tot / max(n, 1):.4f}{kd_msg} val_loss {val_loss:.4f} "
              f"val_acc {val_acc:.4f} val_hi {val_hi:.4f} {dt:.0f}s", flush=True)
        new_log = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_log:
                w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "seconds"])
            w.writerow([epoch, tot / max(n, 1), val_loss, val_acc, round(dt, 1)])

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc, "cfg": cfg}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_acc": best_acc, "steps": steps,
                    **({"kd": kd_state(kd)} if kd is not None else {})}, last_path)

    # Final predictions from the best checkpoint: val (for calibration) and test (report only).
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    logits, idx = predict(model, val_dl, device, amp, tta)
    val_acc = write_preds(val_df, logits, idx, os.path.join(out_dir, "preds", f"{run}_val.csv"))
    test_df = load_pairs(d["pairs_csv"], "test", limit and max(limit // 4, 1), cfg.get("seed", 0))
    if len(test_df):
        logits, idx = predict(model, make_loader(test_df, cfg, False, device), device, amp, tta)
        test_acc = write_preds(test_df, logits, idx, os.path.join(out_dir, "preds", f"{run}_test.csv"))
        print(f"best val_acc {val_acc:.4f} test_acc(all pairs) {test_acc:.4f}", flush=True)
    print(f"done, outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()

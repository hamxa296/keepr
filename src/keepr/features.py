"""Feature cache: run a frozen pretrained backbone once over every image in pairs.csv.

    python -m keepr.features --backbone efficientnet_b0 --root /kaggle/input/phototriage-keepr \
        --out /kaggle/working/feats
    python -m keepr.features --backbone clip_vitb16 --root /kaggle/input/phototriage-keepr \
        --out /kaggle/working/feats

Writes feats/<backbone>.npy (float16, shape (n_images, dim)) and feats/<backbone>_index.csv
(row, img_path), the contract in docs/file_contracts.md. Backbones:
  efficientnet_b0  timm ImageNet weights, global-average-pooled 1280-d
  clip_vitb16      openai/clip-vit-base-patch16 image encoder, 512-d projected embedding
                   (the space CLIP compares images in; not L2-normalised here)
Both use the eval transform (resize short side 224, centre crop 224) with each model's own
normalisation, so cached features match what the fine-tuned student sees at test time.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from keepr.data import IMAGENET_MEAN, IMAGENET_STD

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class Images(Dataset):
    def __init__(self, paths, root, tf):
        self.paths, self.root, self.tf = paths, root, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.root, self.paths[i])) as im:
            return self.tf(im.convert("RGB"))


def build(backbone: str, size: int):
    if backbone == "efficientnet_b0":
        import timm
        model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
        mean, std, interp = IMAGENET_MEAN, IMAGENET_STD, T.InterpolationMode.BILINEAR
        fwd = model
    elif backbone == "clip_vitb16":
        from transformers import CLIPVisionModelWithProjection
        model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")
        mean, std, interp = CLIP_MEAN, CLIP_STD, T.InterpolationMode.BICUBIC
        fwd = lambda x: model(pixel_values=x).image_embeds
    else:
        raise SystemExit(f"unknown backbone {backbone}")
    tf = T.Compose([T.Resize(size, interpolation=interp), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])
    return model.eval(), fwd, tf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["efficientnet_b0", "clip_vitb16"])
    ap.add_argument("--root", required=True, help="image root that pairs.csv paths are relative to")
    ap.add_argument("--pairs", default="data/processed/pairs.csv")
    ap.add_argument("--out", default="feats")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="first N images only, for debugging")
    args = ap.parse_args(argv)

    pairs = pd.read_csv(args.pairs)
    paths = sorted(set(pairs.img_a) | set(pairs.img_b))[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, fwd, tf = build(args.backbone, args.size)
    model.to(device)
    dl = DataLoader(Images(paths, args.root, tf), batch_size=args.batch, num_workers=args.workers,
                    pin_memory=device.type == "cuda")
    print(f"{args.backbone}: {len(paths)} images on {device}", flush=True)

    feats, t0 = [], time.time()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for k, x in enumerate(dl):
            feats.append(fwd(x.to(device, non_blocking=True)).float().cpu().numpy())
            if k % 20 == 0:
                print(f"  batch {k}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    feats = np.concatenate(feats).astype(np.float16)
    if not np.isfinite(feats).all():
        raise SystemExit("non-finite features (fp16 overflow?); rerun with autocast off")

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, f"{args.backbone}.npy"), feats)
    pd.DataFrame({"row": range(len(paths)), "img_path": paths}).to_csv(
        os.path.join(args.out, f"{args.backbone}_index.csv"), index=False)
    print(f"wrote {args.out}/{args.backbone}.npy shape={feats.shape} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

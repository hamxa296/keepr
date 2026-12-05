"""Pair dataset over data/processed/pairs.csv (see docs/file_contracts.md)."""
from __future__ import annotations

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(size: int, train: bool) -> T.Compose:
    """Train: mild crop + flip (aesthetics are sensitive to framing, so keep scale >= 0.8).
    Eval: resize short side then centre crop, the same as the ONNX export path."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.75, 1.333)),
                          T.RandomHorizontalFlip(), *norm])
    return T.Compose([T.Resize(size), T.CenterCrop(size), *norm])


def load_pairs(pairs_csv: str, split: str | None = None, limit: int | None = None,
               seed: int = 0) -> pd.DataFrame:
    df = pd.read_csv(pairs_csv, dtype={"pair_id": str, "series_id": str})
    if split is not None:
        df = df[df["split"] == split]
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed)
    return df.reset_index(drop=True)


class SharedPairAug:
    """Same random crop (as fractions of each image) and the same flip for both photos of a pair.

    With independent augmentation, img_a and img_b get different crops, so part of the score gap the
    model must explain is crop noise, not photo quality. Sharing the draw keeps the comparison fair
    (D16). Scale and ratio match build_transform's train crop."""

    def __init__(self, size: int, scale=(0.8, 1.0), ratio=(0.75, 1.333)):
        self.size, self.scale, self.ratio = size, scale, ratio
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __call__(self, im_a: Image.Image, im_b: Image.Image):
        top, left, h, w = T.RandomResizedCrop.get_params(im_a, self.scale, self.ratio)
        fr = (top / im_a.height, left / im_a.width, h / im_a.height, w / im_a.width)
        flip = torch.rand(1).item() < 0.5
        out = []
        for im in (im_a, im_b):
            t, l = round(fr[0] * im.height), round(fr[1] * im.width)
            hh, ww = max(1, round(fr[2] * im.height)), max(1, round(fr[3] * im.width))
            x = TF.resized_crop(im, t, l, hh, ww, [self.size, self.size])
            if flip:
                x = TF.hflip(x)
            out.append(self.norm(x))
        return out


class PairDataset(Dataset):
    """Returns (img_a, img_b, label, vote_frac, index). Paths in pairs.csv are relative to image_root.

    pair_aug="shared" (train only) draws one crop and flip per pair; "independent" (the D5 default)
    augments each photo on its own."""

    def __init__(self, pairs: pd.DataFrame, image_root: str, size: int = 224, train: bool = False,
                 pair_aug: str = "independent"):
        if pair_aug not in ("independent", "shared"):
            raise ValueError(f"pair_aug must be independent or shared, got {pair_aug!r}")
        self.df = pairs
        self.root = image_root
        self.tf = build_transform(size, train)
        self.shared = SharedPairAug(size) if (train and pair_aug == "shared") else None

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, rel: str) -> torch.Tensor:
        with Image.open(os.path.join(self.root, rel)) as im:
            return self.tf(im.convert("RGB"))

    def _open(self, rel: str) -> Image.Image:
        with Image.open(os.path.join(self.root, rel)) as im:
            return im.convert("RGB")

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        vote = float(r["vote_frac"]) if "vote_frac" in r and pd.notna(r["vote_frac"]) else float(r["label"])
        if self.shared is not None:
            a, b = self.shared(self._open(r["img_a"]), self._open(r["img_b"]))
        else:
            a, b = self._load(r["img_a"]), self._load(r["img_b"])
        return a, b, torch.tensor(float(r["label"])), torch.tensor(vote), i

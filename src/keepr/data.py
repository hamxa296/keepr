"""Pair dataset over data/processed/pairs.csv (see docs/file_contracts.md)."""
from __future__ import annotations

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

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


class PairDataset(Dataset):
    """Returns (img_a, img_b, label, vote_frac, index). Paths in pairs.csv are relative to image_root."""

    def __init__(self, pairs: pd.DataFrame, image_root: str, size: int = 224, train: bool = False):
        self.df = pairs
        self.root = image_root
        self.tf = build_transform(size, train)

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, rel: str) -> torch.Tensor:
        with Image.open(os.path.join(self.root, rel)) as im:
            return self.tf(im.convert("RGB"))

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        vote = float(r["vote_frac"]) if "vote_frac" in r and pd.notna(r["vote_frac"]) else float(r["label"])
        return (self._load(r["img_a"]), self._load(r["img_b"]),
                torch.tensor(float(r["label"])), torch.tensor(vote), i)

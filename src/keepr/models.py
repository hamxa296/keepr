"""Siamese student: backbone, face-state heads, fusion layer.

Feasibility week only needs the per-photo scorer and the Siamese wrapper; face heads come later.
"""
from __future__ import annotations

import timm
import torch
from torch import nn


class Scorer(nn.Module):
    """Per-photo quality score s(x). This is the module exported to ONNX for the app."""

    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class SiameseRanker(nn.Module):
    """Bradley-Terry pair model: logit P(A preferred) = s(A) - s(B), shared weights."""

    def __init__(self, scorer: Scorer):
        super().__init__()
        self.scorer = scorer

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        s = self.scorer(torch.cat([a, b]))  # one pass keeps BatchNorm stats consistent across A and B
        sa, sb = s.chunk(2)
        return sa - sb


def build_model(cfg: dict) -> SiameseRanker:
    m = cfg.get("model", {})
    return SiameseRanker(Scorer(m.get("backbone", "efficientnet_b0"), m.get("pretrained", True),
                                m.get("dropout", 0.2)))

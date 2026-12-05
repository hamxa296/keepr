"""Siamese student: backbone, face-state heads, fusion layer.

Feasibility week only needs the per-photo scorer and the Siamese wrapper; face heads come later.

Backbones (model.backbone):
  any timm name               e.g. efficientnet_b0 (ImageNet), the D5 student
  openclip:<arch>:<tag>       e.g. openclip:MobileCLIP2-S0:dfndr2b, an open_clip image encoder (D25)
  hfclip:<repo>               e.g. hfclip:wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M, a Hugging Face CLIP
                              vision tower with its projection (D25)
CLIP-pretrained backbones expect CLIP normalisation: set data.norm=clip with them.
"""
from __future__ import annotations

import timm
import torch
from torch import nn


class _OpenClipVisual(nn.Module):
    def __init__(self, arch: str, tag: str | None):
        super().__init__()
        import open_clip
        model = open_clip.create_model(arch, pretrained=tag)  # train-time branches kept (no reparam)
        self.visual = model.visual

    def forward(self, x):
        return self.visual(x)


class _HFClipVisual(nn.Module):
    def __init__(self, repo: str, pretrained: bool):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        self.m = (CLIPVisionModelWithProjection.from_pretrained(repo) if pretrained
                  else CLIPVisionModelWithProjection(CLIPVisionConfig.from_pretrained(repo)))

    def forward(self, x):
        return self.m(pixel_values=x).image_embeds


def make_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    if name.startswith("openclip:"):
        _, arch, tag = name.split(":", 2)
        bb = _OpenClipVisual(arch, tag if pretrained else None)
    elif name.startswith("hfclip:"):
        bb = _HFClipVisual(name.split(":", 1)[1], pretrained)
    else:
        bb = timm.create_model(name, pretrained=pretrained, num_classes=0)
        return bb, bb.num_features
    with torch.no_grad():
        was = bb.training
        bb.eval()
        dim = bb(torch.zeros(1, 3, 224, 224)).shape[-1]
        bb.train(was)
    return bb, dim


class Scorer(nn.Module):
    """Per-photo quality score s(x). This is the module exported to ONNX for the app."""

    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone, self.num_features = make_backbone(backbone, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.num_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class SiameseRanker(nn.Module):
    """Bradley-Terry pair model: logit P(A preferred) = s(A) - s(B), shared weights."""

    def __init__(self, scorer: Scorer):
        super().__init__()
        self.scorer = scorer

    def forward(self, a: torch.Tensor, b: torch.Tensor, return_feats: bool = False):
        f = self.scorer.backbone(torch.cat([a, b]))  # one pass keeps BatchNorm stats consistent across A and B
        s = self.scorer.head(f).squeeze(-1)
        sa, sb = s.chunk(2)
        return (sa - sb, f) if return_feats else sa - sb


def build_model(cfg: dict) -> SiameseRanker:
    m = cfg.get("model", {})
    return SiameseRanker(Scorer(m.get("backbone", "efficientnet_b0"), m.get("pretrained", True),
                                m.get("dropout", 0.2)))

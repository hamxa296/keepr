"""Feature distillation from frozen foundation-model teachers into the student (D25 steps 2-3).

The student's pooled backbone feature goes through one small projector per teacher and is trained
to match that teacher's image embedding of *the same augmented crop*. Recipe from the literature:
  * CLIP-KD (CVPR 2024): plain feature mimicry is the strongest single CLIP distillation loss.
  * CSKD (2023): align a MobileNetV2 to CLIP features on unlabelled photos first, then fine-tune on
    aesthetics labels.
  * UNIC (ECCV 2024) / AM-RADIO (CVPR 2024): several teachers into one student, one MLP projector per
    teacher, teacher features standardised with running statistics, cosine + smooth-L1 loss, and
    "teacher dropping" (per image, always keep the teacher with the largest loss, drop each other
    teacher with probability p) so no teacher dominates.
The projectors are training-only; the exported Scorer is unchanged (backbone + linear head).

Config (train.feat_kd), off unless `teachers` is non-empty:
  teachers: [clip_l14]        keys of keepr.probe.BACKBONES
  lambda: 1.0                 weight of the KD term during pair training (0 = pre-training only)
  pretrain_epochs: 10         stage 1: KD only, on every train-split photo (no labels used)
  pretrain_lr: 5.0e-4
  pretrain_batch: 64
  pretrain_scale: [0.35, 1.0] RandomResizedCrop scale in stage 1
  drop_p: 0.25                teacher dropping probability (ignored with one teacher)
  proj_hidden: 1024
  extra_images: []            stage-1 only: globs under data.image_root of unlabelled photos, e.g.
                              "**/test_imgs/*.JPG" (Phototriage's official test split has no labels and
                              shares no series with our train/val/test)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import transforms as T


def _find(tf, cls):
    for t in getattr(tf, "transforms", []):
        if isinstance(t, cls):
            return t
    return None


class Teacher(nn.Module):
    """Frozen teacher. Takes the student's normalised batch, re-normalises and resizes it for itself."""

    def __init__(self, name: str):
        super().__init__()
        from keepr.probe import build_backbone
        self.name = name
        model, fwd, tf = build_backbone(name)
        self.model, self._fwd = model.eval().requires_grad_(False), fwd
        nz = _find(tf, T.Normalize)
        rs = _find(tf, T.CenterCrop) or _find(tf, T.Resize)
        size = rs.size if rs is not None else 224
        self.size = int(size[0] if isinstance(size, (tuple, list)) else size)
        self.register_buffer("mean", torch.tensor(nz.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(nz.std).view(1, 3, 1, 1), persistent=False)
        with torch.no_grad():
            self.dim = int(self._fwd(torch.zeros(1, 3, self.size, self.size)).shape[-1])

    def train(self, mode: bool = True):  # always eval: no dropout, frozen norms
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, s_mean: torch.Tensor, s_std: torch.Tensor) -> torch.Tensor:
        x = (x.float() * s_std + s_mean - self.mean) / self.std
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            return self._fwd(x).float()


class _Standardizer(nn.Module):
    """Running mean/var of a teacher's features (UNIC feature standardisation)."""

    def __init__(self, dim: int, momentum: float = 0.99):
        super().__init__()
        self.m = momentum
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("n", torch.zeros(()))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if self.training:
            mu, var = t.mean(0).detach(), t.var(0, unbiased=False).detach()
            if self.n == 0:
                self.mean.copy_(mu); self.var.copy_(var)
            else:
                self.mean.mul_(self.m).add_((1 - self.m) * mu)
                self.var.mul_(self.m).add_((1 - self.m) * var)
            self.n += 1
        return (t - self.mean) / (self.var + 1e-6).sqrt()


class FeatKD(nn.Module):
    """Teachers + per-teacher projectors + loss. Only the projectors (and standardisers) train."""

    def __init__(self, cfg: dict, student_dim: int, s_mean, s_std):
        super().__init__()
        self.teachers = nn.ModuleList([Teacher(n) for n in cfg["teachers"]])
        h = int(cfg.get("proj_hidden", 1024))
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(student_dim, h), nn.GELU(), nn.Linear(h, t.dim))
                                   for t in self.teachers])
        self.std = nn.ModuleList([_Standardizer(t.dim) for t in self.teachers])
        self.drop_p = float(cfg.get("drop_p", 0.25))
        self.register_buffer("s_mean", torch.tensor(s_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("s_std", torch.tensor(s_std).view(1, 3, 1, 1), persistent=False)
        for t in self.teachers:
            print(f"feat_kd: teacher {t.name} dim={t.dim} size={t.size} "
                  f"params={sum(p.numel() for p in t.parameters()) / 1e6:.0f}M", flush=True)

    def trainable(self):
        return list(self.proj.parameters())

    def loss(self, x: torch.Tensor, f_student: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
        """x: the student's input batch (normalised); f_student: its pooled backbone features."""
        per = []
        for t, p, st in zip(self.teachers, self.proj, self.std):
            z = st(t(x, self.s_mean, self.s_std))
            y = p(f_student.float())
            per.append((1 - F.cosine_similarity(y, z, dim=-1)) + F.smooth_l1_loss(y, z, reduction="none").mean(-1))
        L = torch.stack(per, 1)  # (B, n_teachers)
        if L.shape[1] > 1 and self.training and self.drop_p > 0:
            keep = torch.rand_like(L) >= self.drop_p
            keep[torch.arange(len(L)), L.detach().argmax(1)] = True
            L = L * keep
        return L.sum(1).mean(), [float(v) for v in torch.stack(per, 1).detach().mean(0)]

"""Camera image encoder producing context tokens."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import timm

_DEFAULT_RESNET34 = "/data_minio/data0/DiffusionDrive/checkpoints/resnet34.a1_in1k.pth"


class ImageEncoder(nn.Module):
    """ResNet-backed feature map flattened to tokens."""

    def __init__(
        self,
        arch: str = "resnet34",
        out_dim: int = 256,
        pretrained: bool = True,
        pretrained_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        weight_path = pretrained_path or _DEFAULT_RESNET34
        kwargs = dict(features_only=True, out_indices=(4,))
        if pretrained and Path(weight_path).is_file():
            self.backbone = timm.create_model(
                arch,
                pretrained=True,
                pretrained_cfg_overlay=dict(file=weight_path),
                **kwargs,
            )
        else:
            self.backbone = timm.create_model(arch, pretrained=False, **kwargs)
        feat_ch = self.backbone.feature_info.channels()[-1]
        self.proj = nn.Conv2d(feat_ch, out_dim, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W)
        Returns:
            tokens: (B, N, D)
        """
        feats = self.backbone(images)[-1]
        feats = self.proj(feats)
        b, c, h, w = feats.shape
        return feats.flatten(2).transpose(1, 2).contiguous()


class StatusEncoder(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, status: torch.Tensor) -> torch.Tensor:
        """(B, S) -> (B, 1, D)"""
        return self.mlp(status).unsqueeze(1)

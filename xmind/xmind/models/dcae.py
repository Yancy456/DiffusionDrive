"""Deep Compression Autoencoder for BEV sketch tensors."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DCAE(nn.Module):
    """
    Compress sketch (B, C*T, H, W) -> latent (B, latent_ch, lh, lw).
    Default: 32x128x256 -> 4x8x12 = 96 spatial tokens.
    """

    def __init__(
        self,
        in_channels: int = 32,
        latent_channels: int = 4,
        latent_h: int = 8,
        latent_w: int = 12,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.latent_h = latent_h
        self.latent_w = latent_w

        c = base_channels
        self.encoder = nn.Sequential(
            ConvBlock(in_channels, c, stride=2),   # /2
            ConvBlock(c, c * 2, stride=2),         # /4
            ConvBlock(c * 2, c * 4, stride=2),     # /8
            ConvBlock(c * 4, c * 4, stride=2),     # /16 -> 8x16 for 128x256
            nn.Conv2d(c * 4, latent_channels, kernel_size=1),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, c * 4, kernel_size=1),
            nn.Upsample(scale_factor=2, mode="nearest"),
            ConvBlock(c * 4, c * 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            ConvBlock(c * 4, c * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            ConvBlock(c * 2, c),
            nn.Upsample(scale_factor=2, mode="nearest"),
            ConvBlock(c, c),
            nn.Conv2d(c, in_channels, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C*T, H, W) or (B, C, T, H, W) -> (B, Z, lh, lw)"""
        if x.ndim == 5:
            b, c, t, h, w = x.shape
            x = x.reshape(b, c * t, h, w)
        z = self.encoder(x)
        z = F.adaptive_avg_pool2d(z, (self.latent_h, self.latent_w))
        return z

    def decode(self, z: torch.Tensor, out_size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """z: (B, Z, lh, lw) -> (B, C*T, H, W)"""
        x = self.decoder(z)
        if out_size is not None:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 5:
            b, c, t, h, w = x.shape
            x_flat = x.reshape(b, c * t, h, w)
            out_size = (h, w)
        else:
            x_flat = x
            out_size = (x.shape[-2], x.shape[-1])
        z = self.encode(x_flat)
        recon = self.decode(z, out_size=out_size)
        return z, recon

    def latent_to_tokens(self, z: torch.Tensor) -> torch.Tensor:
        """(B, Z, H, W) -> (B, H*W, Z)"""
        b, c, h, w = z.shape
        return z.flatten(2).transpose(1, 2).contiguous()

    def tokens_to_latent(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, N, Z) -> (B, Z, lh, lw)"""
        b, n, c = tokens.shape
        assert n == self.latent_h * self.latent_w
        return tokens.transpose(1, 2).reshape(b, c, self.latent_h, self.latent_w)

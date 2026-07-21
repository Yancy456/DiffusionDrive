"""Full X-Mind BEV world-model: camera/status condition + RBD + DC-AE."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from xmind.models.dcae import DCAE
from xmind.models.image_encoder import ImageEncoder, StatusEncoder
from xmind.models.rbd_transformer import RBDTransformer


class XMindBEV(nn.Module):
    def __init__(
        self,
        dcae: DCAE,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_blocks: int = 5,
        ffn_dim: int = 1024,
        dropout: float = 0.0,
        num_train_timesteps: int = 1000,
        timesteps: Optional[list] = None,
        ddim_eta: float = 0.0,
        image_arch: str = "resnet34",
        image_pretrained_path: Optional[str] = None,
        status_dim: int = 8,
        freeze_dcae: bool = True,
        sketch_hw: tuple = (128, 256),
    ) -> None:
        super().__init__()
        self.dcae = dcae
        self.sketch_hw = sketch_hw
        if freeze_dcae:
            for p in self.dcae.parameters():
                p.requires_grad = False
            self.dcae.eval()

        self.image_encoder = ImageEncoder(
            arch=image_arch, out_dim=embed_dim, pretrained_path=image_pretrained_path
        )
        self.status_encoder = StatusEncoder(in_dim=status_dim, out_dim=embed_dim)
        num_tokens = dcae.latent_h * dcae.latent_w
        self.rbd = RBDTransformer(
            latent_channels=dcae.latent_channels,
            num_tokens=num_tokens,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_blocks=num_blocks,
            ffn_dim=ffn_dim,
            dropout=dropout,
            num_train_timesteps=num_train_timesteps,
            timesteps=timesteps,
            ddim_eta=ddim_eta,
        )

    def encode_context(self, camera: torch.Tensor, status: torch.Tensor) -> torch.Tensor:
        img_tokens = self.image_encoder(camera)
        status_tok = self.status_encoder(status)
        return torch.cat([status_tok, img_tokens], dim=1)

    def forward_train(
        self,
        camera: torch.Tensor,
        status: torch.Tensor,
        sketch: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        sketch: (B, C, T, H, W)
        """
        dcae_trainable = any(p.requires_grad for p in self.dcae.parameters())
        with torch.set_grad_enabled(dcae_trainable):
            z0 = self.dcae.encode(sketch)
        if not dcae_trainable:
            z0 = z0.detach()

        context = self.encode_context(camera, status)
        loss_eps, _, x0_hat = self.rbd.forward_train(z0, context)

        recon = self.dcae.decode(x0_hat, out_size=self.sketch_hw)
        if sketch.ndim == 5:
            b, c, t, h, w = sketch.shape
            target = sketch.reshape(b, c * t, h, w)
        else:
            target = sketch
        loss_img = F.mse_loss(recon, target)

        return {
            "loss_eps": loss_eps,
            "loss_img": loss_img,
            "z0": z0,
        }

    @torch.no_grad()
    def forward_infer(self, camera: torch.Tensor, status: torch.Tensor) -> Dict[str, torch.Tensor]:
        context = self.encode_context(camera, status)
        z = self.rbd.forward_infer(
            context,
            latent_hw=(self.dcae.latent_h, self.dcae.latent_w),
        )
        recon = self.dcae.decode(z, out_size=self.sketch_hw)
        c = 4
        t = recon.shape[1] // c
        sketch = recon.reshape(recon.shape[0], c, t, recon.shape[-2], recon.shape[-1])
        sketch = sketch.clamp(0.0, 1.0)
        return {"sketch": sketch, "latent": z, "recon_flat": recon}

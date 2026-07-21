"""Recurrent Block Diffusion Transformer with layered DDIM denoising."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from diffusers import DDIMScheduler


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 4, dim),
        )
        self.dim = dim

    @staticmethod
    def sinusoidal(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=timesteps.device))
            * torch.arange(half, device=timesteps.device).float()
            / half
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(timesteps, self.dim))


class RBDBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.time_proj = nn.Linear(dim, dim * 2)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        scale, shift = self.time_proj(time_emb).chunk(2, dim=-1)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x)
        x = x + self.cross_attn(h, context, context, need_weights=False)[0]
        x = x + self.ffn(self.norm3(x))
        return x


class RBDTransformer(nn.Module):
    """
    K Transformer blocks = K discrete denoising steps on a DDPM noise schedule.

    Train: teacher-forcing — block k sees x_{t_k} and predicts epsilon.
    Infer: serial DDIM updates (default eta=0) across blocks in one forward.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        num_tokens: int = 96,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_blocks: int = 5,
        ffn_dim: int = 1024,
        dropout: float = 0.0,
        num_train_timesteps: int = 1000,
        timesteps: Optional[Sequence[int]] = None,
        ddim_eta: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.ddim_eta = float(ddim_eta)
        self.timesteps = list(timesteps) if timesteps is not None else [800, 600, 400, 200, 0]
        assert len(self.timesteps) == num_blocks

        self.in_proj = nn.Linear(latent_channels, embed_dim)
        self.out_proj = nn.Linear(embed_dim, latent_channels)
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)
        self.time_embed = TimestepEmbedding(embed_dim)
        self.blocks = nn.ModuleList(
            [RBDBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)]
        )
        self.eps_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, latent_channels),
        )

        self.scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            prediction_type="epsilon",
            beta_schedule="linear",
            clip_sample=False,
        )
        # Register K discrete inference steps matching configured timesteps.
        self._set_infer_timesteps()

    def _set_infer_timesteps(self, device: Optional[torch.device] = None) -> None:
        """Register K inference steps. With T=1000,K=5 this yields [800,600,400,200,0]."""
        self.scheduler.set_timesteps(num_inference_steps=self.num_blocks, device=device)

    def _tokens_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z.flatten(2).transpose(1, 2).contiguous()

    def _latent_from_tokens(self, tokens: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        b, n, c = tokens.shape
        h, w = hw
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    def predict_eps(
        self,
        block: RBDBlock,
        x_tokens: torch.Tensor,
        context: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(x_tokens) + self.pos_emb
        t_emb = self.time_embed(t)
        h = block(h, context, t_emb)
        return self.eps_head(h)

    def forward_train(
        self,
        z0: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Teacher-forcing: each block sees GT-noised latent at its t_k.
        Returns mean eps MSE, per-block eps preds, and an x0 estimate from the
        first (highest-noise) step for optional image loss.
        """
        device = z0.device
        b = z0.shape[0]
        hw = (z0.shape[-2], z0.shape[-1])
        noise = torch.randn_like(z0)
        losses: List[torch.Tensor] = []
        eps_preds: List[torch.Tensor] = []
        x0_hat = z0

        for block, t_val in zip(self.blocks, self.timesteps):
            t = torch.full((b,), t_val, device=device, dtype=torch.long)
            if t_val == 0:
                xt = z0
                target = torch.zeros_like(noise)
            else:
                xt = self.scheduler.add_noise(z0, noise, t)
                target = noise
            xt_tokens = self._tokens_from_latent(xt)
            eps_hat = self.predict_eps(block, xt_tokens, context, t)
            eps_hat_lat = self._latent_from_tokens(eps_hat, hw)
            losses.append(torch.mean((eps_hat_lat - target) ** 2))
            eps_preds.append(eps_hat_lat)

            if t_val > 0:
                # pred_original_sample from epsilon parameterization
                alphas_cumprod = self.scheduler.alphas_cumprod.to(device=device, dtype=z0.dtype)
                a_bar = alphas_cumprod[t_val]
                x0_hat = (xt - (1.0 - a_bar).sqrt() * eps_hat_lat) / a_bar.sqrt().clamp_min(1e-8)

        return torch.stack(losses).mean(), eps_preds, x0_hat

    @torch.no_grad()
    def forward_infer(
        self,
        context: torch.Tensor,
        latent_hw: Tuple[int, int],
        generator: Optional[torch.Generator] = None,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """One forward: x_T -> K DDIM block updates -> x0."""
        device = context.device
        b = context.shape[0]
        h, w = latent_hw
        c = self.latent_channels
        eta_val = self.ddim_eta if eta is None else float(eta)

        self._set_infer_timesteps(device=device)
        infer_ts = [int(t) for t in self.scheduler.timesteps.tolist()]
        assert len(infer_ts) == self.num_blocks

        x = torch.randn(b, c, h, w, device=device, generator=generator)
        for block, t_val in zip(self.blocks, infer_ts):
            t = torch.full((b,), int(t_val), device=device, dtype=torch.long)
            x_tokens = self._tokens_from_latent(x)
            eps_hat = self.predict_eps(block, x_tokens, context, t)
            eps_hat_lat = self._latent_from_tokens(eps_hat, (h, w))
            step_out = self.scheduler.step(
                eps_hat_lat,
                int(t_val),
                x,
                eta=eta_val,
                generator=generator,
            )
            x = step_out.prev_sample

        return x

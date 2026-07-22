"""Standard ε-prediction Transformer with multi-step DDIM sampling."""

from __future__ import annotations

from typing import Optional, Tuple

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


class DenoiseBlock(nn.Module):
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


class DenoiseTransformer(nn.Module):
    """
    Stacked Transformer blocks for ε-prediction at a single timestep.

    Train: sample t ~ U(0, T-1), predict noise on x_t.
    Infer: multi-step DDIM (default eta=0).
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
        num_inference_steps: int = 50,
        ddim_eta: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = int(num_inference_steps)
        self.ddim_eta = float(ddim_eta)

        self.in_proj = nn.Linear(latent_channels, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)
        self.time_embed = TimestepEmbedding(embed_dim)
        self.blocks = nn.ModuleList(
            [DenoiseBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)]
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
        # Register schedule as buffer so DataParallel moves it per replica.
        # DDIMScheduler is not nn.Module; shared scheduler state breaks multi-GPU.
        self.register_buffer(
            "alphas_cumprod",
            self.scheduler.alphas_cumprod.clone(),
            persistent=False,
        )

    def _add_noise(
        self,
        z0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        b = z0.shape[0]
        a_bar = self.alphas_cumprod[t].to(dtype=z0.dtype).view(b, 1, 1, 1)
        return a_bar.sqrt() * z0 + (1.0 - a_bar).sqrt() * noise

    def _tokens_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z.flatten(2).transpose(1, 2).contiguous()

    def _latent_from_tokens(self, tokens: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        b, n, c = tokens.shape
        h, w = hw
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ε for noisy latent x at timestep(s) t. Returns (B, C, H, W)."""
        hw = (x.shape[-2], x.shape[-1])
        h = self.in_proj(self._tokens_from_latent(x)) + self.pos_emb
        t_emb = self.time_embed(t)
        for block in self.blocks:
            h = block(h, context, t_emb)
        eps_tok = self.eps_head(h)
        return self._latent_from_tokens(eps_tok, hw)

    def forward_train(
        self,
        z0: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Random-t ε-MSE training.
        Returns loss_eps, eps_hat, x0_hat.
        """
        device = z0.device
        b = z0.shape[0]
        noise = torch.randn_like(z0)
        t = torch.randint(0, self.num_train_timesteps, (b,), device=device, dtype=torch.long)
        xt = self._add_noise(z0, noise, t)
        eps_hat = self.forward(xt, t, context)
        loss_eps = torch.mean((eps_hat - noise) ** 2)

        a_bar = self.alphas_cumprod[t].to(dtype=z0.dtype).view(b, 1, 1, 1)
        x0_hat = (xt - (1.0 - a_bar).sqrt() * eps_hat) / a_bar.sqrt().clamp_min(1e-8)
        return loss_eps, eps_hat, x0_hat

    @torch.no_grad()
    def forward_infer(
        self,
        context: torch.Tensor,
        latent_hw: Tuple[int, int],
        generator: Optional[torch.Generator] = None,
        eta: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Multi-step DDIM from pure noise to x0."""
        device = context.device
        b = context.shape[0]
        h, w = latent_hw
        c = self.latent_channels
        eta_val = self.ddim_eta if eta is None else float(eta)
        steps = self.num_inference_steps if num_inference_steps is None else int(num_inference_steps)

        self.scheduler.set_timesteps(num_inference_steps=steps, device=device)
        x = torch.randn(b, c, h, w, device=device, generator=generator)
        for t_val in self.scheduler.timesteps:
            t = torch.full((b,), int(t_val), device=device, dtype=torch.long)
            eps_hat = self.forward(x, t, context)
            step_out = self.scheduler.step(
                eps_hat,
                int(t_val),
                x,
                eta=eta_val,
                generator=generator,
            )
            x = step_out.prev_sample
        return x

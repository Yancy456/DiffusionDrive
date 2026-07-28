import torch
from torch import nn
from torch.nn import functional as F

from ..fusers.bev_wan_dit import BevWanDiT
from ..fusers.utils import cosine_beta_schedule, extract


class FutureSketchDiffuser(nn.Module):
    """Conditional diffusion model for a compact stack of future BEV sketches."""

    def __init__(
        self,
        feature_channels=336,
        num_classes=6,
        num_future=3,
        latent_size=100,
        num_timesteps=1000,
        sampling_timesteps=4,
        dit_num_layers=4,
        dit_dim=384,
        dit_ffn_dim=1536,
        dit_num_heads=8,
        dit_patch_size=2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_future = num_future
        self.sketch_channels = num_classes * num_future
        self.latent_size = latent_size
        self.num_timesteps = num_timesteps
        self.sampling_timesteps = sampling_timesteps

        self.feature_projection = nn.Conv2d(
            feature_channels, self.sketch_channels, 1
        )
        self.action_projection = nn.Sequential(
            nn.Linear(num_future * 3, dit_dim),
            nn.SiLU(),
            nn.Linear(dit_dim, self.sketch_channels),
        )
        self.dit = BevWanDiT(
            in_planes=self.sketch_channels,
            dim=dit_dim,
            ffn_dim=dit_ffn_dim,
            num_heads=dit_num_heads,
            num_layers=dit_num_layers,
            patch_size=dit_patch_size,
        )

        betas = cosine_beta_schedule(num_timesteps).float()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer(
            "sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod - 1),
        )

    def _condition(self, current_feature, ego_futures):
        condition = self.feature_projection(current_feature)
        condition = F.interpolate(
            condition,
            size=(self.latent_size, self.latent_size),
            mode="bilinear",
            align_corners=False,
        )
        action = self.action_projection(ego_futures.flatten(1))
        return condition + action[:, :, None, None]

    def _target(self, future_masks):
        target = future_masks.flatten(1, 2)
        return F.interpolate(
            target,
            size=(self.latent_size, self.latent_size),
            mode="area",
        )

    def _q_sample(self, target, timestep, noise):
        return (
            extract(self.sqrt_alphas_cumprod, timestep, target.shape) * target
            + extract(self.sqrt_one_minus_alphas_cumprod, timestep, target.shape)
            * noise
        )

    def _model_prediction(self, noisy, condition, timestep):
        prediction = self.dit(noisy, timestep, condition)
        noise = (
            extract(self.sqrt_recip_alphas_cumprod, timestep, noisy.shape) * noisy
            - prediction
        ) / extract(self.sqrt_recipm1_alphas_cumprod, timestep, noisy.shape)
        return prediction, noise

    def _reshape_logits(self, prediction, output_size):
        prediction = F.interpolate(
            prediction,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        return prediction.reshape(
            prediction.shape[0],
            self.num_future,
            self.num_classes,
            *output_size,
        )

    def forward(
        self,
        current_feature,
        ego_futures,
        future_masks=None,
        future_valid=None,
    ):
        condition = self._condition(current_feature, ego_futures)
        if self.training:
            target = self._target(future_masks)
            noise = torch.randn_like(target)
            timestep = torch.randint(
                0,
                self.num_timesteps,
                (target.shape[0],),
                device=target.device,
            )
            noisy = self._q_sample(target, timestep, noise)
            prediction, _ = self._model_prediction(noisy, condition, timestep)
            pixel_loss = F.mse_loss(prediction, target, reduction="none")
            pixel_loss = pixel_loss.reshape(
                target.shape[0],
                self.num_future,
                self.num_classes,
                self.latent_size,
                self.latent_size,
            )
            valid = future_valid[:, :, None, None, None]
            diffusion_loss = (pixel_loss * valid).sum() / (
                valid.sum()
                * self.num_classes
                * self.latent_size
                * self.latent_size
            ).clamp_min(1)
            logits = self._reshape_logits(prediction, future_masks.shape[-2:])
            return logits, diffusion_loss

        prediction = self._sample(condition)
        logits = self._reshape_logits(prediction, (200, 200))
        return logits, prediction.new_zeros(())

    @torch.no_grad()
    def _sample(self, condition):
        sample = torch.randn_like(condition)
        times = torch.linspace(
            -1, self.num_timesteps - 1, self.sampling_timesteps + 1
        )
        times = list(reversed(times.int().tolist()))
        for time, next_time in zip(times[:-1], times[1:]):
            timestep = torch.full(
                (sample.shape[0],), time, device=sample.device, dtype=torch.long
            )
            prediction, noise = self._model_prediction(sample, condition, timestep)
            if next_time < 0:
                sample = prediction
                continue
            alpha_next = self.alphas_cumprod[next_time]
            sample = prediction * alpha_next.sqrt() + noise * (1 - alpha_next).sqrt()
        return sample

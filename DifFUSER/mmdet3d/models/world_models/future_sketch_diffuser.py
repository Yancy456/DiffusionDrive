import torch
from torch import nn
from torch.nn import functional as F

from ..fusers.bev_wan_dit import BevWanVideoDiT
from ..fusers.utils import cosine_beta_schedule, extract
from ..heads.segm.vanilla import sigmoid_focal_loss, sigmoid_xent_loss


class TrajectoryEncoder(nn.Module):
    def __init__(self, dim, num_waypoints):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.point_embed = nn.Sequential(
            nn.Linear(3, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_waypoints, dim))
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, trajectory):
        tokens = self.point_embed(trajectory)
        return tokens + self.pos_embed[:, : trajectory.shape[1]]


class ModalityTokenEncoder(nn.Module):
    """Encode a BEV feature map into DiT cross-attn tokens."""

    def __init__(self, in_channels, dim, latent_size, patch_size=2):
        super().__init__()
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, feature):
        feature = F.interpolate(
            feature,
            size=(self.latent_size, self.latent_size),
            mode="bilinear",
            align_corners=False,
        )
        tokens = self.proj(feature)
        return tokens.flatten(2).transpose(1, 2)


class FutureSketchDiffuser(nn.Module):
    """Spatiotemporal diffusion over current+future BEV sketch video.

    Camera/LiDAR are dual-stream conditions (tokens + t=0 spatial cond).
    Future frames rely on temporal attention and trajectory tokens.
    """

    def __init__(
        self,
        camera_channels=80,
        lidar_channels=256,
        num_classes=7,
        num_future=3,
        latent_size=100,
        num_timesteps=1000,
        sampling_timesteps=4,
        dit_num_layers=8,
        dit_dim=512,
        dit_ffn_dim=2048,
        dit_num_heads=8,
        dit_patch_size=(1, 2, 2),
        classes=None,
        loss="focal",
        output_size=200,
        # backward-compatible unused alias
        feature_channels=None,
    ):
        super().__init__()
        self.camera_channels = camera_channels
        self.lidar_channels = lidar_channels
        self.num_classes = num_classes
        self.num_future = num_future
        self.num_frames = 1 + num_future
        self.latent_size = latent_size
        self.num_timesteps = num_timesteps
        self.sampling_timesteps = sampling_timesteps
        self.classes = list(classes) if classes is not None else [
            f"class_{index}" for index in range(num_classes)
        ]
        self.loss = loss
        self.output_size = output_size

        if isinstance(dit_patch_size, int):
            dit_patch_size = (1, dit_patch_size, dit_patch_size)
        spatial_patch = dit_patch_size[-1]

        self.camera_encoder = ModalityTokenEncoder(
            camera_channels, dit_dim, latent_size, spatial_patch
        )
        self.lidar_encoder = ModalityTokenEncoder(
            lidar_channels, dit_dim, latent_size, spatial_patch
        )
        self.spatial_projection = nn.Conv2d(
            camera_channels + lidar_channels, num_classes, 1
        )
        self.trajectory_encoder = TrajectoryEncoder(dit_dim, num_future)
        self.dit = BevWanVideoDiT(
            in_planes=num_classes,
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
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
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

    def _resize_pair(self, camera_feature, lidar_feature):
        if camera_feature.shape[-2:] != lidar_feature.shape[-2:]:
            lidar_feature = F.interpolate(
                lidar_feature,
                size=camera_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return camera_feature, lidar_feature

    def _condition(self, camera_feature, lidar_feature, ego_trajectory):
        camera_feature, lidar_feature = self._resize_pair(
            camera_feature, lidar_feature
        )
        camera_tokens = self.camera_encoder(camera_feature)
        lidar_tokens = self.lidar_encoder(lidar_feature)
        traj_tokens = self.trajectory_encoder(ego_trajectory)
        context_tokens = torch.cat(
            [camera_tokens, lidar_tokens, traj_tokens], dim=1
        )

        fused = torch.cat([camera_feature, lidar_feature], dim=1)
        spatial = self.spatial_projection(fused)
        spatial = F.interpolate(
            spatial,
            size=(self.latent_size, self.latent_size),
            mode="bilinear",
            align_corners=False,
        )
        # Strong spatial condition only on the current frame (t=0).
        condition = spatial.new_zeros(
            spatial.shape[0],
            self.num_classes,
            self.num_frames,
            self.latent_size,
            self.latent_size,
        )
        condition[:, :, 0] = spatial
        return condition, context_tokens

    def _target(self, current_masks, future_masks):
        video = torch.cat(
            [current_masks.unsqueeze(2), future_masks.transpose(1, 2)], dim=2
        )
        b, c, t, h, w = video.shape
        video = video.reshape(b, c * t, h, w)
        video = F.interpolate(
            video,
            size=(self.latent_size, self.latent_size),
            mode="area",
        )
        return video.reshape(b, c, t, self.latent_size, self.latent_size)

    def _q_sample(self, target, timestep, noise):
        return (
            extract(self.sqrt_alphas_cumprod, timestep, target.shape) * target
            + extract(self.sqrt_one_minus_alphas_cumprod, timestep, target.shape)
            * noise
        )

    def _model_prediction(self, noisy, condition, timestep, context_tokens):
        prediction = self.dit(
            noisy, timestep, condition, context_tokens=context_tokens
        )
        noise = (
            extract(self.sqrt_recip_alphas_cumprod, timestep, noisy.shape) * noisy
            - prediction
        ) / extract(self.sqrt_recipm1_alphas_cumprod, timestep, noisy.shape)
        return prediction, noise

    def _frame_valid(self, future_valid):
        current = torch.ones(
            future_valid.shape[0],
            1,
            device=future_valid.device,
            dtype=future_valid.dtype,
        )
        return torch.cat([current, future_valid], dim=1)

    def _reshape_logits(self, prediction, output_size):
        b, c, t, _, _ = prediction.shape
        prediction = prediction.reshape(
            b, c * t, prediction.shape[-2], prediction.shape[-1]
        )
        prediction = F.interpolate(
            prediction,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        prediction = prediction.reshape(b, c, t, output_size[0], output_size[1])
        return prediction.permute(0, 2, 1, 3, 4).contiguous()

    def loss_from_logits(self, logits, target):
        losses = {}
        for index, name in enumerate(self.classes):
            if self.loss == "xent":
                loss = sigmoid_xent_loss(logits[:, index], target[:, index])
            elif self.loss == "focal":
                loss = sigmoid_focal_loss(logits[:, index], target[:, index])
            else:
                raise ValueError(f"unsupported loss: {self.loss}")
            losses[f"{name}/{self.loss}"] = loss
        return losses

    def forward(
        self,
        camera_feature,
        lidar_feature,
        ego_trajectory,
        current_masks=None,
        future_masks=None,
        future_valid=None,
    ):
        condition, context_tokens = self._condition(
            camera_feature, lidar_feature, ego_trajectory
        )
        if self.training:
            target = self._target(current_masks, future_masks)
            noise = torch.randn_like(target)
            timestep = torch.randint(
                0,
                self.num_timesteps,
                (target.shape[0],),
                device=target.device,
            )
            noisy = self._q_sample(target, timestep, noise)
            prediction, _ = self._model_prediction(
                noisy, condition, timestep, context_tokens
            )
            pixel_loss = F.mse_loss(prediction, target, reduction="none")
            frame_valid = self._frame_valid(future_valid)[:, None, :, None, None]
            diffusion_loss = (pixel_loss * frame_valid).sum() / (
                frame_valid.sum()
                * self.num_classes
                * self.latent_size
                * self.latent_size
            ).clamp_min(1.0)
            logits = self._reshape_logits(prediction, future_masks.shape[-2:])
            return logits, diffusion_loss

        prediction = self._sample(condition, context_tokens)
        logits = self._reshape_logits(
            prediction, (self.output_size, self.output_size)
        )
        return logits, prediction.new_zeros(())

    @torch.no_grad()
    def _sample(self, condition, context_tokens):
        sample = torch.randn_like(condition)
        times = torch.linspace(
            -1, self.num_timesteps - 1, self.sampling_timesteps + 1
        )
        times = list(reversed(times.int().tolist()))
        for time, next_time in zip(times[:-1], times[1:]):
            timestep = torch.full(
                (sample.shape[0],), time, device=sample.device, dtype=torch.long
            )
            prediction, noise = self._model_prediction(
                sample, condition, timestep, context_tokens
            )
            if next_time < 0:
                sample = prediction
                continue
            alpha_next = self.alphas_cumprod[next_time]
            sample = (
                prediction * alpha_next.sqrt() + noise * (1 - alpha_next).sqrt()
            )
        return sample

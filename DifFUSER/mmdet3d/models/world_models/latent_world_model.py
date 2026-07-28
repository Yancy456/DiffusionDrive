import math

import torch
from torch import nn


class ActionResidualBlock(nn.Module):
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(16, channels)
        self.conv1 = nn.Conv2d(channels, hidden_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(16, hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, channels, 3, padding=1)
        self.action_affine = nn.Sequential(
            nn.Linear(3, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels * 2),
        )
        self.activation = nn.SiLU()

    def forward(self, x, action):
        residual = x
        x = self.conv1(self.activation(self.norm1(x)))
        scale, shift = self.action_affine(action).chunk(2, dim=-1)
        x = self.norm2(x)
        x = x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        x = self.conv2(self.activation(x))
        return residual + x


class LatentWorldModel(nn.Module):
    """Action-conditioned recurrent transition over dense fused BEV features."""

    def __init__(self, channels=336, hidden_channels=336, num_blocks=3, num_future=3):
        super().__init__()
        self.num_future = num_future
        self.blocks = nn.ModuleList(
            [
                ActionResidualBlock(channels, hidden_channels)
                for _ in range(num_blocks)
            ]
        )
        self.output = nn.Conv2d(channels, channels, 3, padding=1)

    @staticmethod
    def _incremental_actions(actions):
        previous = torch.zeros_like(actions)
        previous[:, 1:] = actions[:, :-1]
        increments = actions - previous
        increments[..., 2] = torch.remainder(
            increments[..., 2] + math.pi, 2 * math.pi
        ) - math.pi
        return increments

    def forward(self, current_feature, ego_futures):
        actions = self._incremental_actions(ego_futures)
        feature = current_feature
        future_features = []
        for step in range(self.num_future):
            transitioned = feature
            for block in self.blocks:
                transitioned = block(transitioned, actions[:, step])
            feature = feature + self.output(transitioned)
            future_features.append(feature)
        return future_features

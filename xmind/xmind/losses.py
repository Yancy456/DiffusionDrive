"""Loss helpers for X-Mind BEV training."""

from __future__ import annotations

import torch


def world_model_loss(
    loss_eps: torch.Tensor,
    loss_img: torch.Tensor,
    lambda_eps: float = 1.0,
    lambda_img: float = 0.1,
) -> torch.Tensor:
    return lambda_eps * loss_eps + lambda_img * loss_img

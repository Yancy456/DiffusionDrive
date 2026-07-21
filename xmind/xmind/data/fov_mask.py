"""CAM_F0 FOV mask for SketchRasterizer BEV coordinates."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from navsim.common.enums import LidarIndex
from navsim.visualization.camera import _transform_pcs_to_images


def build_f0_fov_mask_for_sketch(
    camera,
    *,
    height: int,
    width: int,
    pixel_size: float,
    fov_scale: float = 1.6,
) -> npt.NDArray[np.bool_]:
    """
    Binary FOV mask aligned with SketchRasterizer output (H, W).

    Sketch convention (after rot90[::-1]):
      x_forward = (row + 0.5) * pixel_size
      y_left    = (col + 0.5 - width / 2) * pixel_size
    """
    rows = np.arange(height)
    cols = np.arange(width)
    cc, rr = np.meshgrid(cols, rows)
    x = (rr + 0.5) * pixel_size
    y = (cc + 0.5 - width / 2.0) * pixel_size
    n = height * width
    lidar_pc = np.zeros((LidarIndex.POSITION.stop, n), dtype=np.float32)
    lidar_pc[0] = x.reshape(-1).astype(np.float32)
    lidar_pc[1] = y.reshape(-1).astype(np.float32)

    img_h, img_w = camera.image.shape[:2]
    k = camera.intrinsics.astype(np.float64).copy()
    k[0, 0] /= fov_scale
    k[1, 1] /= fov_scale
    _, in_fov = _transform_pcs_to_images(
        lidar_pc,
        camera.sensor2lidar_rotation.astype(np.float32),
        camera.sensor2lidar_translation.astype(np.float32),
        k.astype(np.float32),
        img_shape=(img_h, img_w),
    )
    return in_fov.reshape(height, width)

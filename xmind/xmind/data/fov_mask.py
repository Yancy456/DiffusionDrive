"""CAM_F0 FOV mask for SketchRasterizer BEV coordinates.

Aligned with ``visualization/export_hdmap_fov_f0.build_f0_fov_mask``:
  ego at bottom-center, forward UP, left LEFT.
"""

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
    Binary FOV mask aligned with SketchRasterizer / hdmap FOV convention (H, W).

      forward_m = (height - 1) * pixel_size
      x_forward = forward_m - (row + 0.5) * pixel_size
      y_left    = (width / 2 - (col + 0.5)) * pixel_size
    """
    forward_m = (height - 1) * pixel_size
    rows = np.arange(height)
    cols = np.arange(width)
    cc, rr = np.meshgrid(cols, rows)
    x = forward_m - (rr + 0.5) * pixel_size
    y = (width / 2.0 - (cc + 0.5)) * pixel_size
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

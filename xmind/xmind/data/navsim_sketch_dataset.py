"""NAVSIM dataset for front-camera-conditioned BEV sketch training."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from nuplan.common.actor_state.state_representation import StateSE2

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader

from xmind.data.fov_mask import build_f0_fov_mask_for_sketch
from xmind.data.sketch_rasterizer import SketchRasterizer

logger = logging.getLogger(__name__)


def _ensure_maps_env(nuplan_maps_root: str) -> None:
    if not os.environ.get("NUPLAN_MAPS_ROOT"):
        os.environ["NUPLAN_MAPS_ROOT"] = nuplan_maps_root


class NavsimSketchDataset(Dataset):
    """
    Yields CAM_F0 RGB + FOV-masked multi-frame sketch GT.

    Samples missing current-frame CAM_F0 are filtered out when require_cameras=True.
    """

    def __init__(
        self,
        openscene_data_root: str,
        nuplan_maps_root: str,
        split: str = "trainval",
        num_history_frames: int = 4,
        num_future_frames: int = 10,
        frame_interval: int = 1,
        has_route: bool = True,
        max_scenes: Optional[int] = None,
        sketch_frames: int = 8,
        sketch_height: int = 128,
        sketch_width: int = 256,
        pixel_size: float = 0.25,
        bev_radius: float = 32.0,
        require_cameras: bool = True,
        load_cameras: bool = True,
        apply_fov_mask: bool = True,
        fov_scale: float = 1.6,
        log_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        _ensure_maps_env(nuplan_maps_root)

        self.root = Path(openscene_data_root)
        self.split = split
        self.num_history = num_history_frames
        self.sketch_frames = sketch_frames
        self.sketch_height = sketch_height
        self.sketch_width = sketch_width
        self.pixel_size = pixel_size
        self.load_cameras = load_cameras
        self.apply_fov_mask = apply_fov_mask and load_cameras
        self.fov_scale = float(fov_scale)
        self.require_cameras = require_cameras and load_cameras

        data_path = self.root / "navsim_logs" / split
        sensor_path = self.root / "sensor_blobs" / split
        self.sensor_path = sensor_path

        current_idx = num_history_frames - 1
        if load_cameras:
            sensor_config = SensorConfig(
                cam_f0=[current_idx],
                cam_l0=False,
                cam_l1=False,
                cam_l2=False,
                cam_r0=False,
                cam_r1=False,
                cam_r2=False,
                cam_b0=False,
                lidar_pc=False,
            )
        else:
            sensor_config = SensorConfig.build_no_sensors()

        # Over-fetch when camera filtering is on so max_scenes counts *valid* samples.
        load_cap = max_scenes
        if require_cameras and max_scenes is not None:
            load_cap = max_scenes * 20

        scene_filter = SceneFilter(
            num_history_frames=num_history_frames,
            num_future_frames=num_future_frames,
            frame_interval=frame_interval,
            has_route=has_route,
            max_scenes=load_cap,
            log_names=log_names,
        )

        self.scene_loader = SceneLoader(
            data_path=data_path,
            sensor_blobs_path=sensor_path,
            scene_filter=scene_filter,
            sensor_config=sensor_config,
        )
        self.rasterizer = SketchRasterizer(
            height=sketch_height,
            width=sketch_width,
            pixel_size=pixel_size,
            bev_radius=bev_radius,
        )
        self._to_tensor = transforms.ToTensor()

        self.tokens = self._filter_tokens()
        if max_scenes is not None:
            self.tokens = self.tokens[:max_scenes]
        print(
            f"NavsimSketchDataset split={split} raw={len(self.scene_loader.tokens)} "
            f"valid={len(self.tokens)} load_cameras={load_cameras} "
            f"apply_fov_mask={self.apply_fov_mask}"
        )

    def _camera_paths_exist(self, token: str) -> bool:
        frames = self.scene_loader.scene_frames_dicts[token]
        current = frames[self.num_history - 1]
        cams = current["cams"]
        cam_map = {k.lower(): v for k, v in cams.items()}
        if "cam_f0" not in cam_map:
            return False
        path = self.sensor_path / cam_map["cam_f0"]["data_path"]
        return path.is_file()

    def _filter_tokens(self) -> List[str]:
        tokens: List[str] = []
        for token in self.scene_loader.tokens:
            frames = self.scene_loader.scene_frames_dicts[token]
            # need enough future frames for sketch T
            end_idx = self.num_history - 1 + self.sketch_frames
            if end_idx > len(frames):
                continue
            if self.require_cameras and not self._camera_paths_exist(token):
                continue
            tokens.append(token)
        return tokens

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        token = self.tokens[idx]
        scene = self.scene_loader.get_scene_from_token(token)
        current_idx = scene.scene_metadata.num_history_frames - 1
        origin = StateSE2(*scene.frames[current_idx].ego_status.ego_pose)

        ann_list = []
        ego_list = []
        for t in range(self.sketch_frames):
            frame = scene.frames[current_idx + t]
            ann_list.append(frame.annotations)
            ego_list.append(StateSE2(*frame.ego_status.ego_pose))

        sketch = self.rasterizer.rasterize_sequence(
            ann_list, ego_list, scene.map_api, origin
        )  # (C,T,H,W)

        sample: Dict[str, Any] = {
            "token": token,
            "sketch": sketch,
        }

        if self.load_cameras:
            cameras = scene.get_agent_input().cameras[-1]
            cam_f0 = cameras.cam_f0
            if self.apply_fov_mask:
                fov = build_f0_fov_mask_for_sketch(
                    cam_f0,
                    height=self.sketch_height,
                    width=self.sketch_width,
                    pixel_size=self.pixel_size,
                    fov_scale=self.fov_scale,
                )
                sample["sketch"] = sketch * torch.from_numpy(fov.astype(np.float32)).view(
                    1, 1, self.sketch_height, self.sketch_width
                )

            f0 = cam_f0.image[28:-28]
            resized = cv2.resize(f0, (512, 256))
            sample["camera"] = self._to_tensor(resized)
        else:
            sample["camera"] = torch.zeros(3, 256, 512, dtype=torch.float32)

        return sample


def collate_sketch_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "token": [b["token"] for b in batch],
        "sketch": torch.stack([b["sketch"] for b in batch], dim=0),
        "camera": torch.stack([b["camera"] for b in batch], dim=0),
    }

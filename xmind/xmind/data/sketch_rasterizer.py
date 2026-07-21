"""BEV sketch rasterizer from NAVSIM map + annotations (multi-hot, multi-frame)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np
import numpy.typing as npt
import torch
from shapely import affinity
from shapely.geometry import Polygon

from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer

from navsim.common.dataclasses import Annotations
from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)


# Aligned with visualization/export_hdmap_fov_f0 (no centerline, no ego)
SKETCH_CHANNEL_NAMES = ("lane", "crosswalk", "vehicle", "pedestrian", "bicycle")
NUM_SKETCH_CHANNELS = len(SKETCH_CHANNEL_NAMES)

_MIN_AGENT_SIZE = 0.6  # pedestrian / bicycle, same as hdmap viz


class SketchRasterizer:
    """Rasterize multi-hot BEV sketches in a fixed ego frame.

    Pixel convention matches ``visualization/export_hdmap_fov_f0.py``:
      ego at bottom-center, forward UP, left LEFT.
      forward_m = (height - 1) * pixel_size
      lateral  = +/- (width / 2) * pixel_size

    Channels: lane (LANE+LANE_CONNECTOR) / crosswalk / vehicle / pedestrian / bicycle.
    """

    def __init__(
        self,
        height: int = 128,
        width: int = 256,
        pixel_size: float = 0.25,
        bev_radius: float = 32.0,
    ) -> None:
        self.height = height
        self.width = width
        self.pixel_size = pixel_size
        self.bev_radius = bev_radius
        self.forward_m = (height - 1) * pixel_size
        self.frame_hw = (height, width)

    def rasterize_frame(
        self,
        annotations: Annotations,
        map_api: AbstractMap,
        ego_pose: StateSE2,
        origin_pose: StateSE2,
    ) -> npt.NDArray[np.float32]:
        """
        Rasterize one frame into multi-hot (C,H,W) in ``origin_pose`` coordinates.

        Boxes in ``annotations`` are in ``ego_pose`` local frame; map is queried
        around ``ego_pose`` then warped into ``origin_pose``.
        """
        sketch = np.zeros((NUM_SKETCH_CHANNELS, self.height, self.width), dtype=np.float32)

        # lane: LANE + LANE_CONNECTOR polygons (same as hdmap viz)
        sketch[0] = self._map_polygon_mask(
            map_api,
            ego_pose,
            origin_pose,
            [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR],
        ).astype(np.float32)
        # crosswalk
        sketch[1] = self._map_polygon_mask(
            map_api,
            ego_pose,
            origin_pose,
            [SemanticMapLayer.CROSSWALK],
        ).astype(np.float32)

        boxes_origin = self._boxes_to_origin(annotations, ego_pose, origin_pose)
        sketch[2] = self._box_mask(boxes_origin, TrackedObjectType.VEHICLE).astype(np.float32)
        sketch[3] = self._box_mask(boxes_origin, TrackedObjectType.PEDESTRIAN).astype(np.float32)
        sketch[4] = self._box_mask(boxes_origin, TrackedObjectType.BICYCLE).astype(np.float32)
        return sketch

    def rasterize_sequence(
        self,
        annotations_list: Sequence[Annotations],
        ego_poses: Sequence[StateSE2],
        map_api: AbstractMap,
        origin_pose: StateSE2,
    ) -> torch.Tensor:
        """Return sketch tensor (C, T, H, W)."""
        assert len(annotations_list) == len(ego_poses)
        frames = [
            self.rasterize_frame(ann, map_api, ego, origin_pose)
            for ann, ego in zip(annotations_list, ego_poses)
        ]
        stacked = np.stack(frames, axis=1)  # (C,T,H,W)
        return torch.from_numpy(stacked)

    def _boxes_to_origin(
        self,
        annotations: Annotations,
        ego_pose: StateSE2,
        origin_pose: StateSE2,
    ) -> List[Tuple[str, npt.NDArray[np.float32]]]:
        """Transform boxes from ego_pose local → origin_pose local."""
        out: List[Tuple[str, npt.NDArray[np.float32]]] = []
        for name, box in zip(annotations.names, annotations.boxes):
            x, y, z, length, width, height, heading = box
            c, s = np.cos(ego_pose.heading), np.sin(ego_pose.heading)
            gx = ego_pose.x + c * x - s * y
            gy = ego_pose.y + s * x + c * y
            gheading = ego_pose.heading + heading
            rel = convert_absolute_to_relative_se2_array(
                origin_pose,
                np.array([[gx, gy, gheading]], dtype=np.float64),
            )[0]
            new_box = np.array(
                [rel[0], rel[1], z, length, width, height, rel[2]],
                dtype=np.float32,
            )
            out.append((name, new_box))
        return out

    def _box_mask(
        self,
        boxes: List[Tuple[str, npt.NDArray[np.float32]]],
        target_type: TrackedObjectType,
    ) -> npt.NDArray[np.bool_]:
        mask = np.zeros(self.frame_hw, dtype=np.uint8)
        for name, box in boxes:
            if name not in tracked_object_types:
                continue
            if tracked_object_types[name] != target_type:
                continue
            x, y, heading = float(box[0]), float(box[1]), float(box[-1])
            length, width, height = float(box[3]), float(box[4]), float(box[5])
            if target_type in (TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE):
                length = max(length, _MIN_AGENT_SIZE)
                width = max(width, _MIN_AGENT_SIZE)
            agent_box = OrientedBox(StateSE2(x, y, heading), length, width, height)
            exterior = np.array(agent_box.geometry.exterior.coords).reshape((-1, 1, 2))
            exterior = self._coords_to_pixel(exterior)
            cv2.fillPoly(mask, [exterior], color=255)
        return mask > 0

    def _map_polygon_mask(
        self,
        map_api: AbstractMap,
        query_pose: StateSE2,
        origin_pose: StateSE2,
        layers: List[SemanticMapLayer],
    ) -> npt.NDArray[np.bool_]:
        map_object_dict = map_api.get_proximal_map_objects(
            point=query_pose.point, radius=self.bev_radius, layers=layers
        )
        mask = np.zeros(self.frame_hw, dtype=np.uint8)
        for layer in layers:
            for map_object in map_object_dict[layer]:
                polygon: Polygon = self._geometry_local_coords(map_object.polygon, origin_pose)
                exterior = np.array(polygon.exterior.coords).reshape((-1, 1, 2))
                exterior = self._coords_to_pixel(exterior)
                cv2.fillPoly(mask, [exterior], color=255)
        return mask > 0

    @staticmethod
    def _geometry_local_coords(geometry, origin: StateSE2):
        a = np.cos(origin.heading)
        b = np.sin(origin.heading)
        d = -np.sin(origin.heading)
        e = np.cos(origin.heading)
        translated = affinity.affine_transform(geometry, [1, 0, 0, 1, -origin.x, -origin.y])
        return affinity.affine_transform(translated, [a, b, d, e, 0, 0])

    def _coords_to_pixel(self, coords: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
        """Map ego-local (x_forward, y_left) → image (col, row); ego@bottom, forward UP."""
        x = coords[..., 0]
        y = coords[..., 1]
        col = (self.width / 2.0 - y / self.pixel_size)
        row = (self.forward_m - x) / self.pixel_size
        return np.stack([col, row], axis=-1).astype(np.int32)

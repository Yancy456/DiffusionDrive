import os
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import mmcv
import numpy as np
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion.map_api import locations as LOCATIONS
from PIL import Image
from pyquaternion import Quaternion


from mmdet3d.core.points import BasePoints, get_points_type
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import LoadAnnotations

from .loading_utils import load_augmented_point_cloud, reduce_LiDAR_beams


def _patch_nuscenes_map_shapely2() -> None:
    """Shapely 2.x: MultiLineString is not directly iterable in nuScenes map_api."""
    from nuscenes.map_expansion.map_api import NuScenesMapExplorer

    if getattr(NuScenesMapExplorer, "_shapely2_patched", False):
        return

    @staticmethod
    def mask_for_lines(lines, mask):
        if lines.geom_type == "MultiLineString":
            line_parts = lines.geoms
        else:
            line_parts = [lines]
        for line in line_parts:
            coords = np.asarray(list(line.coords), np.int32)
            coords = coords.reshape((-1, 2))
            cv2.polylines(mask, [coords], False, 1, 2)
        return mask

    NuScenesMapExplorer.mask_for_lines = mask_for_lines
    NuScenesMapExplorer._shapely2_patched = True


@PIPELINES.register_module()
class LoadMultiViewImageFromFiles:
    """Load multi channel images from a list of separate channel files.

    Expects results['image_paths'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type="unchanged"):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data. \
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filename = results["image_paths"]
        # img is of shape (h, w, c, num_views)
        # modified for waymo
        images = []
        h, w = 0, 0
        for name in filename:
            images.append(Image.open(name))
        
        #TODO: consider image padding in waymo

        results["filename"] = filename
        # unravel to list, see `DefaultFormatBundle` in formating.py
        # which will transpose each image separately and then stack into array
        results["img"] = images
        # [1600, 900]
        results["img_shape"] = images[0].size
        results["ori_shape"] = images[0].size
        # Set initial values for default meta_keys
        results["pad_shape"] = images[0].size
        results["scale_factor"] = 1.0
        
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f"(to_float32={self.to_float32}, "
        repr_str += f"color_type='{self.color_type}')"
        return repr_str


@PIPELINES.register_module()
class LoadPointsFromMultiSweeps:
    """Load points from multiple sweeps.

    This is usually used for nuScenes dataset to utilize previous sweeps.

    Args:
        sweeps_num (int): Number of sweeps. Defaults to 10.
        load_dim (int): Dimension number of the loaded points. Defaults to 5.
        use_dim (list[int]): Which dimension to use. Defaults to [0, 1, 2, 4].
        pad_empty_sweeps (bool): Whether to repeat keyframe when
            sweeps is empty. Defaults to False.
        remove_close (bool): Whether to remove close points.
            Defaults to False.
        test_mode (bool): If test_model=True used for testing, it will not
            randomly sample sweeps but select the nearest N frames.
            Defaults to False.
    """

    def __init__(
        self,
        sweeps_num=10,
        load_dim=5,
        use_dim=[0, 1, 2, 4],
        pad_empty_sweeps=False,
        remove_close=False,
        test_mode=False,
        load_augmented=None,
        reduce_beams=None,
    ):
        self.load_dim = load_dim
        self.sweeps_num = sweeps_num
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        self.use_dim = use_dim
        self.pad_empty_sweeps = pad_empty_sweeps
        self.remove_close = remove_close
        self.test_mode = test_mode
        self.load_augmented = load_augmented
        self.reduce_beams = reduce_beams

    def _load_points(self, lidar_path):
        """Private function to load point clouds data.

        Args:
            lidar_path (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
        mmcv.check_file_exist(lidar_path)
        if self.load_augmented:
            assert self.load_augmented in ["pointpainting", "mvp"]
            virtual = self.load_augmented == "mvp"
            points = load_augmented_point_cloud(
                lidar_path, virtual=virtual, reduce_beams=self.reduce_beams
            )
        elif lidar_path.endswith(".npy"):
            points = np.load(lidar_path)
        else:
            points = np.fromfile(lidar_path, dtype=np.float32)
        return points

    def _remove_close(self, points, radius=1.0):
        """Removes point too close within a certain radius from origin.

        Args:
            points (np.ndarray | :obj:`BasePoints`): Sweep points.
            radius (float): Radius below which points are removed.
                Defaults to 1.0.

        Returns:
            np.ndarray: Points after removing.
        """
        if isinstance(points, np.ndarray):
            points_numpy = points
        elif isinstance(points, BasePoints):
            points_numpy = points.tensor.numpy()
        else:
            raise NotImplementedError
        x_filt = np.abs(points_numpy[:, 0]) < radius
        y_filt = np.abs(points_numpy[:, 1]) < radius
        not_close = np.logical_not(np.logical_and(x_filt, y_filt))
        return points[not_close]

    def __call__(self, results):
        """Call function to load multi-sweep point clouds from files.

        Args:
            results (dict): Result dict containing multi-sweep point cloud \
                filenames.

        Returns:
            dict: The result dict containing the multi-sweep points data. \
                Added key and value are described below.

                - points (np.ndarray | :obj:`BasePoints`): Multi-sweep point \
                    cloud arrays.
        """
        points = results["points"]
        points.tensor[:, 4] = 0
        sweep_points_list = [points]
        ts = results["timestamp"] / 1e6
        if self.pad_empty_sweeps and len(results["sweeps"]) == 0:
            for i in range(self.sweeps_num):
                if self.remove_close:
                    sweep_points_list.append(self._remove_close(points))
                else:
                    sweep_points_list.append(points)
        else:
            if len(results["sweeps"]) <= self.sweeps_num:
                choices = np.arange(len(results["sweeps"]))
            elif self.test_mode:
                choices = np.arange(self.sweeps_num)
            else:
                # NOTE: seems possible to load frame -11?
                if not self.load_augmented:
                    choices = np.random.choice(
                        len(results["sweeps"]), self.sweeps_num, replace=False
                    )
                else:
                    # don't allow to sample the earliest frame, match with Tianwei's implementation.
                    choices = np.random.choice(
                        len(results["sweeps"]) - 1, self.sweeps_num, replace=False
                    )
            for idx in choices:
                sweep = results["sweeps"][idx]
                points_sweep = self._load_points(sweep["data_path"])
                points_sweep = np.copy(points_sweep).reshape(-1, self.load_dim)

                # TODO: make it more general
                if self.reduce_beams and self.reduce_beams < 32:
                    points_sweep = reduce_LiDAR_beams(points_sweep, self.reduce_beams)

                if self.remove_close:
                    points_sweep = self._remove_close(points_sweep)
                sweep_ts = sweep["timestamp"] / 1e6
                points_sweep[:, :3] = (
                    points_sweep[:, :3] @ sweep["sensor2lidar_rotation"].T
                )
                points_sweep[:, :3] += sweep["sensor2lidar_translation"]
                points_sweep[:, 4] = ts - sweep_ts
                points_sweep = points.new_point(points_sweep)
                sweep_points_list.append(points_sweep)

        points = points.cat(sweep_points_list)
        points = points[:, self.use_dim]
        results["points"] = points
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        return f"{self.__class__.__name__}(sweeps_num={self.sweeps_num})"


@PIPELINES.register_module()
class LoadBEVSegmentation:
    _MAP_LAYER_MAPPINGS = {
        "drivable_area*": ["road_segment", "lane"],
        "divider": ["road_divider", "lane_divider"],
    }

    def __init__(
        self,
        dataset_root: str,
        xbound: Tuple[float, float, float],
        ybound: Tuple[float, float, float],
        classes: Tuple[str, ...],
        object_classes: Sequence[str],
        vehicle_classes: Sequence[str],
        pedestrian_classes: Sequence[str],
        ego_size: Tuple[float, float],
    ) -> None:
        super().__init__()
        patch_h = ybound[1] - ybound[0]
        patch_w = xbound[1] - xbound[0]
        canvas_h = int(patch_h / ybound[2])
        canvas_w = int(patch_w / xbound[2])
        self.xbound = xbound
        self.ybound = ybound
        self.patch_size = (patch_h, patch_w)
        self.canvas_size = (canvas_h, canvas_w)
        self.classes = classes
        self.object_classes = list(object_classes)
        self.vehicle_classes = set(vehicle_classes)
        self.pedestrian_classes = set(pedestrian_classes)
        self.ego_length, self.ego_width = ego_size

        self.class_to_index = {name: index for index, name in enumerate(self.classes)}
        self.agent_classes = {"vehicle", "pedestrian", "ego", "ego_traj"}

        _patch_nuscenes_map_shapely2()
        self.maps = {}
        for location in LOCATIONS:
            self.maps[location] = NuScenesMap(dataset_root, location)

    def _is_map_class(self, name: str) -> bool:
        return name not in self.agent_classes

    def _map_layer_names(self, name: str) -> List[str]:
        if name in self._MAP_LAYER_MAPPINGS:
            return self._MAP_LAYER_MAPPINGS[name]
        return [name]

    def _metric_to_pixel(self, points_xy: np.ndarray) -> np.ndarray:
        rows = (points_xy[:, 0] - self.xbound[0]) / self.xbound[2]
        cols = (points_xy[:, 1] - self.ybound[0]) / self.ybound[2]
        pixels = np.stack([cols, rows], axis=-1)
        pixels = np.rint(pixels).astype(np.int32)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, self.canvas_size[1] - 1)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, self.canvas_size[0] - 1)
        return pixels

    def _fill_polygon(self, mask: np.ndarray, points_xy: np.ndarray) -> None:
        if points_xy.shape[0] < 3:
            return
        pixels = self._metric_to_pixel(points_xy)
        cv2.fillPoly(mask, [pixels], 1)

    def _draw_polyline(
        self, mask: np.ndarray, points_xy: np.ndarray, width_m: float = 1.5
    ) -> None:
        if points_xy.shape[0] < 2:
            return
        pixels = self._metric_to_pixel(points_xy.astype(np.float32))
        thickness = max(1, int(round(width_m / self.xbound[2])))
        cv2.polylines(mask, [pixels], isClosed=False, color=1, thickness=thickness)

    def _rasterize_agents(self, data: Dict[str, Any], labels: np.ndarray) -> None:
        vehicle_index = self.class_to_index["vehicle"]
        pedestrian_index = self.class_to_index["pedestrian"]

        gt_bboxes_3d = data["gt_bboxes_3d"]
        gt_labels_3d = data["gt_labels_3d"]
        if len(gt_bboxes_3d) > 0:
            corners = gt_bboxes_3d.corners.detach().cpu().numpy()
            for box_index in range(corners.shape[0]):
                label_id = int(gt_labels_3d[box_index])
                if label_id < 0 or label_id >= len(self.object_classes):
                    continue
                class_name = self.object_classes[label_id]
                if class_name in self.vehicle_classes:
                    channel = vehicle_index
                elif class_name in self.pedestrian_classes:
                    channel = pedestrian_index
                else:
                    continue
                polygon = corners[box_index, [0, 3, 7, 4], :2]
                self._fill_polygon(labels[channel], polygon)

        ego_index = self.class_to_index["ego"]
        half_length = self.ego_length * 0.5
        half_width = self.ego_width * 0.5
        ego_corners = np.array(
            [
                [half_length, half_width],
                [half_length, -half_width],
                [-half_length, -half_width],
                [-half_length, half_width],
            ],
            dtype=np.float32,
        )
        ego2lidar = np.linalg.inv(data["lidar2ego"])
        lidar_aug = data["lidar_aug_matrix"]
        ego_corners_h = np.concatenate(
            [ego_corners, np.zeros((4, 1), dtype=np.float32), np.ones((4, 1), dtype=np.float32)],
            axis=1,
        )
        lidar_corners_h = (ego2lidar @ ego_corners_h.T).T
        aug_corners_h = (lidar_aug @ lidar_corners_h.T).T
        self._fill_polygon(labels[ego_index], aug_corners_h[:, :2])

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        lidar2point = data["lidar_aug_matrix"]
        point2lidar = np.linalg.inv(lidar2point)
        lidar2ego = data["lidar2ego"]
        ego2global = data["ego2global"]
        lidar2global = ego2global @ lidar2ego @ point2lidar

        map_pose = lidar2global[:2, 3]
        patch_box = (map_pose[0], map_pose[1], self.patch_size[0], self.patch_size[1])

        rotation = lidar2global[:3, :3]
        v = np.dot(rotation, np.array([1, 0, 0]))
        yaw = np.arctan2(v[1], v[0])
        patch_angle = yaw / np.pi * 180

        map_class_names = [name for name in self.classes if self._is_map_class(name)]
        mappings = {}
        for name in map_class_names:
            mappings[name] = self._map_layer_names(name)

        layer_names = []
        for name in mappings:
            layer_names.extend(mappings[name])
        layer_names = list(set(layer_names))

        location = data["location"]
        masks = self.maps[location].get_map_mask(
            patch_box=patch_box,
            patch_angle=patch_angle,
            layer_names=layer_names,
            canvas_size=self.canvas_size,
        )
        masks = masks.transpose(0, 2, 1)
        masks = masks.astype(bool)

        num_classes = len(self.classes)
        labels = np.zeros((num_classes, *self.canvas_size), dtype=np.float32)
        for k, name in enumerate(self.classes):
            if not self._is_map_class(name):
                continue
            for layer_name in mappings[name]:
                index = layer_names.index(layer_name)
                labels[k, masks[index]] = 1

        self._rasterize_agents(data, labels)

        data["gt_masks_bev"] = labels
        return data


@PIPELINES.register_module()
class LoadFutureBEVSegmentation(LoadBEVSegmentation):
    """Rasterize future keyframes in each future ego-LiDAR coordinate system."""

    @staticmethod
    def _transform(rotation, translation):
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = Quaternion(rotation).rotation_matrix
        transform[:3, 3] = translation
        return transform

    def _future_lidar2global(self, info):
        lidar2ego = self._transform(
            info["lidar2ego_rotation"], info["lidar2ego_translation"]
        )
        ego2global = self._transform(
            info["ego2global_rotation"], info["ego2global_translation"]
        )
        return ego2global @ lidar2ego

    def _rasterize_future_agents(self, info, lidar_aug, labels):
        valid = info["valid_flag"] if "valid_flag" in info else np.ones(
            len(info["gt_names"]), dtype=bool
        )
        for box, class_name, is_valid in zip(
            info["gt_boxes"], info["gt_names"], valid
        ):
            if not is_valid:
                continue
            if class_name in self.vehicle_classes:
                channel = self.class_to_index["vehicle"]
            elif class_name in self.pedestrian_classes:
                channel = self.class_to_index["pedestrian"]
            else:
                continue
            center = box[:2]
            half_length, half_width = box[3] * 0.5, box[4] * 0.5
            corners = np.array(
                [
                    [half_length, half_width],
                    [half_length, -half_width],
                    [-half_length, -half_width],
                    [-half_length, half_width],
                ],
                dtype=np.float32,
            )
            yaw = box[6]
            rotation = np.array(
                [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
                dtype=np.float32,
            )
            corners = corners @ rotation.T + center
            corners_h = np.concatenate(
                [corners, np.zeros((4, 1), dtype=np.float32), np.ones((4, 1), dtype=np.float32)],
                axis=1,
            )
            corners = (lidar_aug @ corners_h.T).T[:, :2]
            self._fill_polygon(labels[channel], corners)

        ego_channel = self.class_to_index["ego"]
        half_length = self.ego_length * 0.5
        half_width = self.ego_width * 0.5
        ego_corners = np.array(
            [
                [half_length, half_width, 0.0, 1.0],
                [half_length, -half_width, 0.0, 1.0],
                [-half_length, -half_width, 0.0, 1.0],
                [-half_length, half_width, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        ego_corners = (lidar_aug @ ego_corners.T).T[:, :2]
        self._fill_polygon(labels[ego_channel], ego_corners)

    def _rasterize_future(self, info, lidar_aug):
        future_lidar2global = self._future_lidar2global(info)
        augmented_lidar2global = future_lidar2global @ np.linalg.inv(lidar_aug)
        map_pose = augmented_lidar2global[:2, 3]
        patch_box = (map_pose[0], map_pose[1], self.patch_size[0], self.patch_size[1])
        forward = augmented_lidar2global[:3, :3] @ np.array([1, 0, 0])
        patch_angle = np.arctan2(forward[1], forward[0]) / np.pi * 180

        map_class_names = [name for name in self.classes if self._is_map_class(name)]
        mappings = {
            name: self._map_layer_names(name) for name in map_class_names
        }
        layer_names = list(
            dict.fromkeys(
                layer_name
                for mapped_names in mappings.values()
                for layer_name in mapped_names
            )
        )
        masks = self.maps[info["location"]].get_map_mask(
            patch_box=patch_box,
            patch_angle=patch_angle,
            layer_names=layer_names,
            canvas_size=self.canvas_size,
        )
        masks = masks.transpose(0, 2, 1).astype(bool)
        labels = np.zeros((len(self.classes), *self.canvas_size), dtype=np.float32)
        for channel, name in enumerate(self.classes):
            if self._is_map_class(name):
                for layer_name in mappings[name]:
                    labels[channel, masks[layer_names.index(layer_name)]] = 1
        self._rasterize_future_agents(info, lidar_aug, labels)
        return labels

    @staticmethod
    def _pose_from_xy_yaw(x, y, yaw):
        pose = np.eye(4, dtype=np.float32)
        c, s = np.cos(yaw), np.sin(yaw)
        pose[0, 0] = c
        pose[0, 1] = -s
        pose[1, 0] = s
        pose[1, 1] = c
        pose[0, 3] = x
        pose[1, 3] = y
        return pose

    def _transform_points_to_frame(self, points_xy, frame_pose):
        """points_xy in current frame -> frame whose pose is frame_pose in current."""
        if points_xy.shape[0] == 0:
            return points_xy
        inv = np.linalg.inv(frame_pose)
        ones = np.ones((points_xy.shape[0], 1), dtype=np.float32)
        homo = np.concatenate([points_xy, np.zeros_like(ones), ones], axis=1)
        return (inv @ homo.T).T[:, :2]

    def _rasterize_ego_traj_channel(self, labels, waypoints_xy, start_index=0):
        if "ego_traj" not in self.class_to_index:
            return
        channel = self.class_to_index["ego_traj"]
        remaining = waypoints_xy[start_index:]
        if remaining.shape[0] == 0:
            return
        # Path starts at ego origin of this frame.
        points = np.concatenate(
            [np.zeros((1, 2), dtype=np.float32), remaining.astype(np.float32)],
            axis=0,
        )
        self._draw_polyline(labels[channel], points, width_m=1.5)

    def __call__(self, data):
        future_infos = data["future_infos"]
        lidar_aug = data["lidar_aug_matrix"]
        current_lidar2global = data["ego2global"] @ data["lidar2ego"]
        current_global2lidar = np.linalg.inv(current_lidar2global)

        masks, valid_steps, ego_futures = [], [], []
        empty = np.zeros((len(self.classes), *self.canvas_size), dtype=np.float32)
        for info in future_infos:
            if info is None:
                masks.append(empty.copy())
                valid_steps.append(0.0)
                ego_futures.append(np.zeros(3, dtype=np.float32))
                continue

            future_lidar2global = self._future_lidar2global(info)
            relative = current_global2lidar @ future_lidar2global
            augmented_relative = lidar_aug @ relative
            forward = augmented_relative[:3, :3] @ np.array([1, 0, 0])
            ego_futures.append(
                np.array(
                    [
                        augmented_relative[0, 3],
                        augmented_relative[1, 3],
                        np.arctan2(forward[1], forward[0]),
                    ],
                    dtype=np.float32,
                )
            )
            masks.append(self._rasterize_future(info, lidar_aug))
            valid_steps.append(1.0)

        ego_futures = np.stack(ego_futures).astype(np.float32)
        future_valid = np.asarray(valid_steps, dtype=np.float32)
        data["gt_masks_bev_future"] = np.stack(masks)
        data["future_valid"] = future_valid
        data["gt_ego_futures"] = ego_futures
        data["gt_ego_trajectory"] = ego_futures.copy()
        data["trajectory_valid"] = future_valid.copy()

        if "ego_traj" in self.class_to_index:
            waypoints_xy = ego_futures[:, :2]
            if "gt_masks_bev" in data:
                self._rasterize_ego_traj_channel(
                    data["gt_masks_bev"], waypoints_xy, start_index=0
                )
            for step, labels in enumerate(data["gt_masks_bev_future"]):
                if future_valid[step] <= 0:
                    continue
                frame_pose = self._pose_from_xy_yaw(
                    ego_futures[step, 0],
                    ego_futures[step, 1],
                    ego_futures[step, 2],
                )
                remaining = self._transform_points_to_frame(
                    waypoints_xy[step:], frame_pose
                )
                # First remaining point is the frame origin after transform.
                if remaining.shape[0] <= 1:
                    continue
                channel = self.class_to_index["ego_traj"]
                self._draw_polyline(
                    labels[channel], remaining.astype(np.float32), width_m=1.5
                )
        return data


@PIPELINES.register_module()
class LoadPointsFromFile:
    """Load Points From File.

    Load sunrgbd and scannet points from file.

    Args:
        coord_type (str): The type of coordinates of points cloud.
            Available options includes:
            - 'LIDAR': Points in LiDAR coordinates.
            - 'DEPTH': Points in depth coordinates, usually for indoor dataset.
            - 'CAMERA': Points in camera coordinates.
        load_dim (int): The dimension of the loaded points.
            Defaults to 6.
        use_dim (list[int]): Which dimensions of the points to be used.
            Defaults to [0, 1, 2]. For KITTI dataset, set use_dim=4
            or use_dim=[0, 1, 2, 3] to use the intensity dimension.
        shift_height (bool): Whether to use shifted height. Defaults to False.
        use_color (bool): Whether to use color features. Defaults to False.
    """

    def __init__(
        self,
        coord_type,
        load_dim=6,
        use_dim=[0, 1, 2],
        shift_height=False,
        use_color=False,
        load_augmented=None,
        reduce_beams=None,
    ):
        self.shift_height = shift_height
        self.use_color = use_color
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        assert (
            max(use_dim) < load_dim
        ), f"Expect all used dimensions < {load_dim}, got {use_dim}"
        assert coord_type in ["CAMERA", "LIDAR", "DEPTH"]

        self.coord_type = coord_type
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.load_augmented = load_augmented
        self.reduce_beams = reduce_beams

    def _load_points(self, lidar_path):
        """Private function to load point clouds data.

        Args:
            lidar_path (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
        mmcv.check_file_exist(lidar_path)
        if self.load_augmented:
            assert self.load_augmented in ["pointpainting", "mvp"]
            virtual = self.load_augmented == "mvp"
            points = load_augmented_point_cloud(
                lidar_path, virtual=virtual, reduce_beams=self.reduce_beams
            )
        elif lidar_path.endswith(".npy"):
            points = np.load(lidar_path)
        else:
            points = np.fromfile(lidar_path, dtype=np.float32)

        return points

    def __call__(self, results):
        """Call function to load points data from file.

        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the point clouds data. \
                Added key and value are described below.

                - points (:obj:`BasePoints`): Point clouds data.
        """
        lidar_path = results["lidar_path"]
        points = self._load_points(lidar_path)
        points = points.reshape(-1, self.load_dim)
        # TODO: make it more general
        if self.reduce_beams and self.reduce_beams < 32:
            points = reduce_LiDAR_beams(points, self.reduce_beams)
        points = points[:, self.use_dim]
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3], np.expand_dims(height, 1), points[:, 3:]], 1
            )
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(
                    color=[
                        points.shape[1] - 3,
                        points.shape[1] - 2,
                        points.shape[1] - 1,
                    ]
                )
            )

        points_class = get_points_type(self.coord_type)
        points = points_class(
            points, points_dim=points.shape[-1], attribute_dims=attribute_dims
        )
        results["points"] = points

        return results


@PIPELINES.register_module()
class LoadAnnotations3D(LoadAnnotations):
    """Load Annotations3D.

    Load instance mask and semantic mask of points and
    encapsulate the items into related fields.

    Args:
        with_bbox_3d (bool, optional): Whether to load 3D boxes.
            Defaults to True.
        with_label_3d (bool, optional): Whether to load 3D labels.
            Defaults to True.
        with_attr_label (bool, optional): Whether to load attribute label.
            Defaults to False.
        with_bbox (bool, optional): Whether to load 2D boxes.
            Defaults to False.
        with_label (bool, optional): Whether to load 2D labels.
            Defaults to False.
        with_mask (bool, optional): Whether to load 2D instance masks.
            Defaults to False.
        with_seg (bool, optional): Whether to load 2D semantic masks.
            Defaults to False.
        with_bbox_depth (bool, optional): Whether to load 2.5D boxes.
            Defaults to False.
        poly2mask (bool, optional): Whether to convert polygon annotations
            to bitmasks. Defaults to True.
    """

    def __init__(
        self,
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False,
        with_bbox=False,
        with_label=False,
        with_mask=False,
        with_seg=False,
        with_bbox_depth=False,
        poly2mask=True,
    ):
        super().__init__(
            with_bbox,
            with_label,
            with_mask,
            with_seg,
            poly2mask,
        )
        self.with_bbox_3d = with_bbox_3d
        self.with_bbox_depth = with_bbox_depth
        self.with_label_3d = with_label_3d
        self.with_attr_label = with_attr_label

    def _load_bboxes_3d(self, results):
        """Private function to load 3D bounding box annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box annotations.
        """
        results["gt_bboxes_3d"] = results["ann_info"]["gt_bboxes_3d"]
        results["bbox3d_fields"].append("gt_bboxes_3d")
        return results

    def _load_bboxes_depth(self, results):
        """Private function to load 2.5D bounding box annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 2.5D bounding box annotations.
        """
        results["centers2d"] = results["ann_info"]["centers2d"]
        results["depths"] = results["ann_info"]["depths"]
        return results

    def _load_labels_3d(self, results):
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        results["gt_labels_3d"] = results["ann_info"]["gt_labels_3d"]
        return results

    def _load_attr_labels(self, results):
        """Private function to load label annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded label annotations.
        """
        results["attr_labels"] = results["ann_info"]["attr_labels"]
        return results

    def __call__(self, results):
        """Call function to load multiple types annotations.

        Args:
            results (dict): Result dict from :obj:`mmdet3d.CustomDataset`.

        Returns:
            dict: The dict containing loaded 3D bounding box, label, mask and
                semantic segmentation annotations.
        """
        results = super().__call__(results)
        if self.with_bbox_3d:
            results = self._load_bboxes_3d(results)
            if results is None:
                return None
        if self.with_bbox_depth:
            results = self._load_bboxes_depth(results)
            if results is None:
                return None
        if self.with_label_3d:
            results = self._load_labels_3d(results)
        if self.with_attr_label:
            results = self._load_attr_labels(results)

        return results

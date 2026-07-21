"""FOV-masked HD BEV export: CAM_F0 + full BEV + front-FOV-masked BEV.

Convention:
  - ego at bottom-center, forward UP, left LEFT
  - layers: LANE / LANE_CONNECTOR / CROSSWALK
  - agents: vehicle / pedestrian / bicycle / ego (solid patches)
  - no walkways / carpark / stop_line
  - CAM_F0 ground FOV, widened by --fov-scale (default 1.6); outside black
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.abstract_map import SemanticMapLayer
from shapely import affinity
from shapely.geometry import Polygon

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.common.enums import LidarIndex
from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types
from navsim.visualization.camera import _transform_pcs_to_images

DEFAULT_TOKENS = [
    "7da6ba784b8b",
    "1198cf572c31",
    "3b1e0182cb14",
    "ce28bbe99d7f",
    "deb455f53c80",
    "bc88b69c56ec",
]

COLORS = {
    "lane": np.array([0.72, 0.85, 0.95]),
    "crosswalk": np.array([0.25, 0.35, 0.85]),
    "vehicle": np.array([0.95, 0.35, 0.65]),
    "pedestrian": np.array([0.55, 0.20, 0.75]),
    "bicycle": np.array([0.15, 0.75, 0.55]),
    "ego": np.array([0.90, 0.15, 0.15]),
}

AGENT_TYPES = {
    TrackedObjectType.VEHICLE: "vehicle",
    TrackedObjectType.PEDESTRIAN: "pedestrian",
    TrackedObjectType.BICYCLE: "bicycle",
}

LAYERS = [
    (SemanticMapLayer.LANE, "lane"),
    (SemanticMapLayer.LANE_CONNECTOR, "lane"),
    (SemanticMapLayer.CROSSWALK, "crosswalk"),
]


def geom_local(geometry, origin: StateSE2):
    a, b = np.cos(origin.heading), np.sin(origin.heading)
    d, e = -np.sin(origin.heading), np.cos(origin.heading)
    t = affinity.affine_transform(geometry, [1, 0, 0, 1, -origin.x, -origin.y])
    return affinity.affine_transform(t, [a, b, d, e, 0, 0])


def ego_xy_to_pixel(x, y, *, width: int, forward_m: float, pixel: float):
    col = (width / 2.0 - y / pixel).astype(np.int32)
    row = ((forward_m - x) / pixel).astype(np.int32)
    return col, row


def draw_poly_rgb(rgb, poly: Polygon, color, *, width: int, forward_m: float, pixel: float):
    if poly.is_empty:
        return
    xs, ys = np.asarray(poly.exterior.xy[0]), np.asarray(poly.exterior.xy[1])
    col, row = ego_xy_to_pixel(xs, ys, width=width, forward_m=forward_m, pixel=pixel)
    pts = np.stack([col, row], axis=1).reshape(-1, 1, 2)
    overlay = rgb.copy()
    cv2.fillPoly(overlay, [pts], color=(float(color[0]), float(color[1]), float(color[2])))
    mask = np.any(overlay != rgb, axis=-1)
    rgb[mask] = overlay[mask]


def draw_box_rgb(rgb, box: OrientedBox, color, *, width: int, forward_m: float, pixel: float):
    corners = box.all_corners()
    xs = np.array([c.x for c in corners])
    ys = np.array([c.y for c in corners])
    col, row = ego_xy_to_pixel(xs, ys, width=width, forward_m=forward_m, pixel=pixel)
    pts = np.stack([col, row], axis=1).reshape(-1, 1, 2)
    cv2.fillPoly(rgb, [pts], color=(float(color[0]), float(color[1]), float(color[2])))


def build_f0_fov_mask(
    camera,
    *,
    height: int,
    width: int,
    forward_m: float,
    pixel: float,
    fov_scale: float = 1.0,
) -> np.ndarray:
    rows = np.arange(height)
    cols = np.arange(width)
    cc, rr = np.meshgrid(cols, rows)
    x = forward_m - (rr + 0.5) * pixel
    y = (width / 2.0 - (cc + 0.5)) * pixel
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


def select_tokens(loader: SceneLoader, root: Path, split: str, cur: int, prefer: list[str], num: int) -> list[str]:
    tokens: list[str] = []
    for prefix in prefer:
        for token in loader.tokens:
            if not token.startswith(prefix):
                continue
            frames = loader.scene_frames_dicts[token]
            cam = {k.lower(): v for k, v in frames[cur]["cams"].items()}
            if "cam_f0" in cam and (root / "sensor_blobs" / split / cam["cam_f0"]["data_path"]).is_file():
                tokens.append(token)
            break
        if len(tokens) >= num:
            break
    if len(tokens) < num:
        for token in loader.tokens:
            if token in tokens:
                continue
            frames = loader.scene_frames_dicts[token]
            cam = {k.lower(): v for k, v in frames[cur]["cams"].items()}
            if "cam_f0" not in cam:
                continue
            if not (root / "sensor_blobs" / split / cam["cam_f0"]["data_path"]).is_file():
                continue
            tokens.append(token)
            if len(tokens) >= num:
                break
    return tokens[:num]


def export(
    *,
    out_dir: Path,
    split: str,
    cur: int,
    num_samples: int,
    fov_scale: float,
    pixel: float,
    forward_m: float,
    lat_m: float,
    max_scenes: int,
    prefer_tokens: list[str],
) -> None:
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    out_dir.mkdir(parents=True, exist_ok=True)

    width = int(2 * lat_m / pixel)
    height = int(forward_m / pixel) + 1

    loader = SceneLoader(
        data_path=root / "navsim_logs" / split,
        sensor_blobs_path=root / "sensor_blobs" / split,
        scene_filter=SceneFilter(
            num_history_frames=4,
            num_future_frames=10,
            frame_interval=1,
            has_route=True,
            max_scenes=max_scenes,
        ),
        sensor_config=SensorConfig(
            cam_f0=[cur],
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        ),
    )
    tokens = select_tokens(loader, root, split, cur, prefer_tokens, num_samples)

    legend_handles = [
        mpatches.Patch(color=COLORS["lane"], label="LANE / LANE_CONNECTOR"),
        mpatches.Patch(color=COLORS["crosswalk"], label="CROSSWALK"),
        mpatches.Patch(color=COLORS["vehicle"], label="VEHICLE"),
        mpatches.Patch(color=COLORS["pedestrian"], label="PEDESTRIAN"),
        mpatches.Patch(color=COLORS["bicycle"], label="BICYCLE"),
        mpatches.Patch(color=COLORS["ego"], label="EGO (self)"),
        mpatches.Patch(facecolor="black", edgecolor="0.4", label="Mask (outside front FOV)"),
        Line2D([0], [0], color="white", lw=1.8, label="FOV boundary"),
    ]
    note = (
        f"Frame: ego at bottom-center, forward UP, left LEFT\n"
        f"Resolution: {pixel} m/px | range: forward {forward_m:.0f} m, lateral +/-{lat_m:.0f} m\n"
        f"FOV: CAM_F0 projected to ground, then widened x{fov_scale}\n"
        f"Layers: lane, crosswalk; agents: vehicle/pedestrian/bicycle\n"
        f"(no walkways, no carpark, no stop line)\n"
        f"Black = occluded / outside front-camera FOV"
    )

    draw_kw = {"width": width, "forward_m": forward_m, "pixel": pixel}
    for i, token in enumerate(tokens):
        scene = loader.get_scene_from_token(token)
        frame = scene.frames[cur]
        ego = StateSE2(*frame.ego_status.ego_pose)
        camera = frame.cameras.cam_f0

        rgb = np.zeros((height, width, 3), np.float32)
        layers_needed = list({layer for layer, _ in LAYERS})
        objs = scene.map_api.get_proximal_map_objects(
            point=ego.point, radius=forward_m + 5, layers=layers_needed
        )
        for layer, key in LAYERS:
            for obj in objs[layer]:
                draw_poly_rgb(rgb, geom_local(obj.polygon, ego), COLORS[key], **draw_kw)

        counts = {"vehicle": 0, "pedestrian": 0, "bicycle": 0}
        for name, box in zip(frame.annotations.names, frame.annotations.boxes):
            if name not in tracked_object_types:
                continue
            ttype = tracked_object_types[name]
            if ttype not in AGENT_TYPES:
                continue
            key = AGENT_TYPES[ttype]
            x, y, heading = float(box[0]), float(box[1]), float(box[-1])
            length, width_box, height_box = float(box[3]), float(box[4]), float(box[5])
            if ttype in (TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE):
                length = max(length, 0.6)
                width_box = max(width_box, 0.6)
            draw_box_rgb(
                rgb,
                OrientedBox(StateSE2(x, y, heading), length, width_box, height_box),
                COLORS[key],
                **draw_kw,
            )
            counts[key] += 1

        ego_fp = CarFootprint.build_from_rear_axle(
            rear_axle_pose=StateSE2(0, 0, 0),
            vehicle_parameters=get_pacifica_parameters(),
        )
        draw_box_rgb(rgb, ego_fp.oriented_box, COLORS["ego"], **draw_kw)

        fov = build_f0_fov_mask(
            camera,
            height=height,
            width=width,
            forward_m=forward_m,
            pixel=pixel,
            fov_scale=fov_scale,
        )
        masked = rgb.copy()
        masked[~fov] = 0.0
        vis = (np.clip(masked, 0, 1) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(fov.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 1)

        cnt_str = f"veh={counts['vehicle']} ped={counts['pedestrian']} bike={counts['bicycle']}"
        fig = plt.figure(figsize=(16.5, 6.4))
        gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 0.95])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        ax_legend = fig.add_subplot(gs[0, 3])

        ax0.imshow(camera.image)
        ax0.set_title("(a) CAM_F0 front camera")
        ax0.axis("off")
        ax1.imshow(np.clip(rgb, 0, 1))
        ax1.set_title(f"(b) Full BEV  ({cnt_str})")
        ax1.axis("off")
        ax2.imshow(vis)
        ax2.set_title(f"(c) BEV x front-FOV x{fov_scale}  (visible {fov.mean() * 100:.0f}%)")
        ax2.axis("off")

        ax_legend.axis("off")
        ax_legend.set_title("Legend", loc="left", fontsize=12, fontweight="bold", pad=8)
        ax_legend.legend(handles=legend_handles, loc="upper left", fontsize=9, frameon=True, fancybox=True)
        ax_legend.text(
            0.02,
            0.30,
            note,
            transform=ax_legend.transAxes,
            fontsize=8,
            va="top",
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#cccccc", alpha=0.95),
        )

        fig.suptitle(
            f"token={token}  |  Front-FOV HD map (no stop/carpark/walkways)  |  ego@bottom, forward UP",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = out_dir / f"fov_{i:02d}_{token[:12]}.png"
        fig.savefig(out, dpi=150, facecolor="white")
        plt.close(fig)
        print("saved", out.name, cnt_str)

    print("remaining:", sorted(p.name for p in out_dir.glob("*.png")))
    print("OUT_DIR", out_dir.resolve())


def parse_args() -> argparse.Namespace:
    xmind_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export front-FOV HD map BEV visualizations.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=xmind_root / "exp" / "viz_hdmap_fov_f0",
        help="Output directory for fov_*.png",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--current-frame", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--fov-scale", type=float, default=1.6)
    parser.add_argument("--pixel", type=float, default=0.125)
    parser.add_argument("--forward-m", type=float, default=64.0)
    parser.add_argument("--lat-m", type=float, default=32.0)
    parser.add_argument("--max-scenes", type=int, default=80)
    parser.add_argument(
        "--prefer-tokens",
        nargs="*",
        default=DEFAULT_TOKENS,
        help="Preferred token prefixes (12-char)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export(
        out_dir=args.out_dir,
        split=args.split,
        cur=args.current_frame,
        num_samples=args.num_samples,
        fov_scale=args.fov_scale,
        pixel=args.pixel,
        forward_m=args.forward_m,
        lat_m=args.lat_m,
        max_scenes=args.max_scenes,
        prefer_tokens=list(args.prefer_tokens),
    )


if __name__ == "__main__":
    main()

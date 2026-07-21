"""Export model-input preview aligned with ``export_hdmap_fov_f0`` FOV / frame notes.

Panels match the HD-map FOV viz:
  (a) CAM_F0 front camera
  (b) Full BEV sketch (no FOV)
  (c) BEV x front-FOV (actual sketch GT fed to the model)

Convention (same as viz_hdmap_fov_f0):
  ego at bottom-center, forward UP, left LEFT.
  layers: lane / crosswalk / vehicle / pedestrian / bicycle (no ego, no centerline)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D

_REPO = Path(__file__).resolve().parents[2]
_XMIND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_XMIND))

from xmind.data.fov_mask import build_f0_fov_mask_for_sketch
from xmind.data.navsim_sketch_dataset import NavsimSketchDataset
from xmind.data.sketch_rasterizer import SKETCH_CHANNEL_NAMES

# Same palette as visualization/export_hdmap_fov_f0.py (no ego)
COLORS = {
    "lane": np.array([0.72, 0.85, 0.95]),
    "crosswalk": np.array([0.25, 0.35, 0.85]),
    "vehicle": np.array([0.95, 0.35, 0.65]),
    "pedestrian": np.array([0.55, 0.20, 0.75]),
    "bicycle": np.array([0.15, 0.75, 0.55]),
}
CHANNEL_COLORS = [COLORS[name] for name in SKETCH_CHANNEL_NAMES]


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def sketch_to_rgb(sketch_cthw: np.ndarray, t: int = 0) -> np.ndarray:
    c = sketch_cthw[:, t]
    h, w = c.shape[1], c.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for i, col in enumerate(CHANNEL_COLORS):
        m = c[i] > 0.5
        rgb[m] = col
    return np.clip(rgb, 0, 1)


def export(cfg: dict) -> None:
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    viz_cfg = cfg["viz_model_input"]

    if "OPENSCENE_DATA_ROOT" in os.environ:
        openscene = os.environ["OPENSCENE_DATA_ROOT"]
    else:
        openscene = data_cfg["openscene_data_root"]
    if "NUPLAN_MAPS_ROOT" in os.environ:
        maps_root = os.environ["NUPLAN_MAPS_ROOT"]
    else:
        maps_root = data_cfg["nuplan_maps_root"]
    os.environ["NUPLAN_MAPS_ROOT"] = maps_root

    out_dir = Path(viz_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    num_samples = int(viz_cfg["num_samples"])
    split = viz_cfg["split"]
    max_scenes = int(viz_cfg["max_scenes"])
    fov_scale = float(data_cfg["fov_scale"])
    height = int(sketch_cfg["height"])
    width = int(sketch_cfg["width"])
    pixel_size = float(sketch_cfg["pixel_size"])
    forward_m = (height - 1) * pixel_size
    lat_m = (width / 2.0) * pixel_size

    dataset = NavsimSketchDataset(
        openscene_data_root=openscene,
        nuplan_maps_root=maps_root,
        split=split,
        num_history_frames=data_cfg["num_history_frames"],
        num_future_frames=data_cfg["num_future_frames"],
        frame_interval=data_cfg["frame_interval"],
        has_route=data_cfg["has_route"],
        max_scenes=max_scenes,
        sketch_frames=sketch_cfg["num_frames"],
        sketch_height=height,
        sketch_width=width,
        pixel_size=pixel_size,
        bev_radius=sketch_cfg["bev_radius"],
        require_cameras=data_cfg["require_cameras"],
        load_cameras=True,
        apply_fov_mask=False,
        fov_scale=fov_scale,
    )
    current_idx = data_cfg["num_history_frames"] - 1

    legend_handles = [
        mpatches.Patch(color=COLORS["lane"], label="LANE / LANE_CONNECTOR"),
        mpatches.Patch(color=COLORS["crosswalk"], label="CROSSWALK"),
        mpatches.Patch(color=COLORS["vehicle"], label="VEHICLE"),
        mpatches.Patch(color=COLORS["pedestrian"], label="PEDESTRIAN"),
        mpatches.Patch(color=COLORS["bicycle"], label="BICYCLE"),
        mpatches.Patch(facecolor="black", edgecolor="0.4", label="Mask (outside front FOV)"),
        Line2D([0], [0], color="white", lw=1.8, label="FOV boundary"),
    ]
    note = (
        f"Frame: ego at bottom-center, forward UP, left LEFT\n"
        f"Resolution: {pixel_size} m/px | range: forward {forward_m:.2f} m, "
        f"lateral +/-{lat_m:.0f} m\n"
        f"FOV: CAM_F0 projected to ground, then widened x{fov_scale}\n"
        f"Layers: lane, crosswalk; agents: vehicle/pedestrian/bicycle\n"
        f"(no ego, no centerline, no walkways/carpark/stop line)\n"
        f"Model camera: CAM_F0 crop [28:-28] -> resize 512x256 -> (3,256,512)\n"
        f"Black = empty / outside front-camera FOV"
    )

    n = min(num_samples, len(dataset))
    for i in range(n):
        sample = dataset[i]
        token = sample["token"]
        sketch_full = sample["sketch"].numpy()  # (C,T,H,W)
        camera_tensor = sample["camera"].numpy()

        scene = dataset.scene_loader.get_scene_from_token(token)
        cam_f0 = scene.frames[current_idx].cameras.cam_f0
        fov = build_f0_fov_mask_for_sketch(
            cam_f0,
            height=height,
            width=width,
            pixel_size=pixel_size,
            fov_scale=fov_scale,
        )
        sketch_masked = sketch_full * fov.astype(np.float32).reshape(1, 1, height, width)

        rgb_full = sketch_to_rgb(sketch_full, 0)
        rgb_masked = sketch_to_rgb(sketch_masked, 0)
        vis = (np.clip(rgb_masked, 0, 1) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            fov.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 1)

        n_veh_px = int((sketch_full[2, 0] > 0.5).sum())
        n_ped_px = int((sketch_full[3, 0] > 0.5).sum())
        n_bike_px = int((sketch_full[4, 0] > 0.5).sum())
        cnt_str = f"veh_px={n_veh_px} ped_px={n_ped_px} bike_px={n_bike_px}"

        fig = plt.figure(figsize=(16.5, 6.4))
        gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 0.95])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        ax_legend = fig.add_subplot(gs[0, 3])

        ax0.imshow(cam_f0.image)
        ax0.set_title("(a) CAM_F0 front camera")
        ax0.axis("off")

        ax1.imshow(rgb_full)
        ax1.set_title(f"(b) Full sketch t=0  ({cnt_str})")
        ax1.axis("off")

        ax2.imshow(vis)
        ax2.set_title(
            f"(c) Sketch x front-FOV x{fov_scale}  (visible {fov.mean() * 100:.0f}%)"
        )
        ax2.axis("off")

        ax_legend.axis("off")
        ax_legend.set_title("Legend", loc="left", fontsize=12, fontweight="bold", pad=8)
        ax_legend.legend(
            handles=legend_handles, loc="upper left", fontsize=9, frameon=True, fancybox=True
        )
        ax_legend.text(
            0.02,
            0.36,
            note
            + f"\nmodel camera tensor={tuple(camera_tensor.shape)}"
            + f"\nsketch GT tensor={tuple(sketch_masked.shape)}"
            + f"\nchannels={list(SKETCH_CHANNEL_NAMES)}",
            transform=ax_legend.transAxes,
            fontsize=8,
            va="top",
            bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#cccccc", alpha=0.95),
        )

        fig.suptitle(
            f"token={token}  |  Model-input sketch (FOV-aligned)  |  ego@bottom, forward UP",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = out_dir / f"input_{i:02d}_{token[:12]}.png"
        fig.savefig(out, dpi=150, facecolor="white")
        plt.close(fig)
        print(
            "saved",
            out.name,
            cnt_str,
            f"fov={fov.mean() * 100:.1f}%",
        )

    print("OUT_DIR", out_dir.resolve())
    print("files:", sorted(p.name for p in out_dir.glob("input_*.png")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export model-input visualizations (FOV-aligned with hdmap viz)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_XMIND / "configs" / "default.yaml"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    export(cfg)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render current and future BEV sketch ground truth for data validation."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config_loader import load_mmcv_config, load_yaml
from mmdet3d.datasets import build_dataset


COLORS = np.asarray(
    [
        [80, 80, 80],
        [255, 180, 0],
        [255, 255, 255],
        [0, 120, 255],
        [255, 60, 60],
        [0, 255, 100],
    ],
    dtype=np.uint8,
)


def render_mask(mask):
    canvas = np.zeros((*mask.shape[-2:], 3), dtype=np.uint8)
    for channel, color in enumerate(COLORS):
        active = mask[channel] > 0.5
        canvas[active] = np.maximum(canvas[active], color)
    return Image.fromarray(canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_config = load_yaml(args.config)
    model_config = load_mmcv_config(run_config["model_config"])
    dataset = build_dataset(model_config.data[run_config["split"]])

    output_dir = Path(run_config["out_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample_index in run_config["sample_indices"]:
        sample = dataset[sample_index]
        current = sample["gt_masks_bev"]
        futures = sample["gt_masks_bev_future"]
        trajectory = sample["gt_ego_futures"]
        panels = [render_mask(current)] + [
            render_mask(future) for future in futures
        ]
        panel_width, panel_height = panels[0].size
        output = Image.new(
            "RGB", (panel_width * len(panels), panel_height + 30), "black"
        )
        draw = ImageDraw.Draw(output)
        titles = ["current"] + [
            f"t+{0.5 * (index + 1):.1f}s "
            f"({trajectory[index, 0]:.1f},{trajectory[index, 1]:.1f},"
            f"{trajectory[index, 2]:.2f})"
            for index in range(len(futures))
        ]
        for index, (panel, title) in enumerate(zip(panels, titles)):
            output.paste(panel, (index * panel_width, 30))
            draw.text((index * panel_width + 5, 8), title, fill="white")
        output.save(output_dir / f"future_gt_{sample_index:06d}.png")


if __name__ == "__main__":
    main()

"""Visualize GT vs predicted BEV sketches."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[2]
_XMIND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_XMIND))

from xmind.data.navsim_sketch_dataset import NavsimSketchDataset, collate_sketch_batch
from xmind.data.sketch_rasterizer import SKETCH_CHANNEL_NAMES
from xmind.models.dcae import DCAE
from xmind.models.xmind_bev import XMindBEV


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def sketch_to_rgb(sketch_cthw: np.ndarray, t: int = 0) -> np.ndarray:
    """Combine multi-hot channels at time t into an RGB preview (hdmap palette)."""
    # sketch: (C,T,H,W) — lane / crosswalk / vehicle / pedestrian / bicycle
    colors = [
        np.array([0.72, 0.85, 0.95]),  # lane
        np.array([0.25, 0.35, 0.85]),  # crosswalk
        np.array([0.95, 0.35, 0.65]),  # vehicle
        np.array([0.55, 0.20, 0.75]),  # pedestrian
        np.array([0.15, 0.75, 0.55]),  # bicycle
    ]
    c = sketch_cthw[:, t]
    h, w = c.shape[1], c.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for i, col in enumerate(colors):
        if i >= c.shape[0]:
            break
        m = c[i] > 0.5
        rgb[m] = col
    return np.clip(rgb, 0, 1)


def build_model(cfg: dict, ckpt_path: Path, device: torch.device) -> XMindBEV:
    dcae_cfg = cfg["dcae"]
    ddim_cfg = cfg["ddim"]
    sketch_cfg = cfg["sketch"]
    dcae = DCAE(
        in_channels=dcae_cfg["in_channels"],
        latent_channels=dcae_cfg["latent_channels"],
        latent_h=dcae_cfg["latent_h"],
        latent_w=dcae_cfg["latent_w"],
        base_channels=dcae_cfg["base_channels"],
    )
    model = XMindBEV(
        dcae=dcae,
        embed_dim=ddim_cfg["embed_dim"],
        num_heads=ddim_cfg["num_heads"],
        num_blocks=ddim_cfg["num_blocks"],
        ffn_dim=ddim_cfg["ffn_dim"],
        dropout=ddim_cfg["dropout"],
        num_train_timesteps=ddim_cfg["num_train_timesteps"],
        num_inference_steps=ddim_cfg["num_inference_steps"],
        ddim_eta=float(ddim_cfg["ddim_eta"]),
        image_arch=ddim_cfg["image_arch"],
        image_pretrained_path=ddim_cfg["image_pretrained_path"],
        freeze_dcae=True,
        sketch_hw=(sketch_cfg["height"], sketch_cfg["width"]),
        sketch_channels=sketch_cfg["num_channels"],
        sketch_frames=sketch_cfg["num_frames"],
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(_XMIND / "configs" / "default.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    infer_cfg = cfg["infer"]

    openscene = os.environ.get("OPENSCENE_DATA_ROOT", data_cfg["openscene_data_root"])
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT", data_cfg["nuplan_maps_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = maps_root

    split = args.split or data_cfg["eval_split"]
    ckpt_path = Path(args.checkpoint or infer_cfg["checkpoint"])
    out_dir = Path(infer_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    num_samples = args.num_samples or infer_cfg["num_samples"]

    dataset = NavsimSketchDataset(
        openscene_data_root=openscene,
        nuplan_maps_root=maps_root,
        split=split,
        num_history_frames=data_cfg["num_history_frames"],
        num_future_frames=data_cfg["num_future_frames"],
        frame_interval=data_cfg["frame_interval"],
        has_route=data_cfg["has_route"],
        max_scenes=max(num_samples * 4, 32),
        sketch_frames=sketch_cfg["num_frames"],
        sketch_height=sketch_cfg["height"],
        sketch_width=sketch_cfg["width"],
        pixel_size=sketch_cfg["pixel_size"],
        bev_radius=sketch_cfg["bev_radius"],
        require_cameras=True,
        load_cameras=True,
        apply_fov_mask=True,
        fov_scale=float(data_cfg["fov_scale"]),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_sketch_batch)

    device = torch.device(args.device)
    model = build_model(cfg, ckpt_path, device)

    saved = 0
    for batch in loader:
        if saved >= num_samples:
            break
        camera = batch["camera"].to(device)
        gt = batch["sketch"][0].cpu().numpy()
        pred = model.forward_infer(camera)["sketch"][0].cpu().numpy()
        token = batch["token"][0]

        fig, axes = plt.subplots(2, 4, figsize=(14, 6))
        for i, t in enumerate([0, 2, 4, 7]):
            axes[0, i].imshow(sketch_to_rgb(gt, t))
            axes[0, i].set_title(f"GT t={t}")
            axes[0, i].axis("off")
            axes[1, i].imshow(sketch_to_rgb(pred, t))
            axes[1, i].set_title(f"Pred t={t}")
            axes[1, i].axis("off")
        fig.suptitle(f"{token} | channels={SKETCH_CHANNEL_NAMES}")
        fig.tight_layout()
        out_path = out_dir / f"{token}.png"
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"saved {out_path}")
        saved += 1

    print(f"Done. Wrote {saved} figures to {out_dir}")


if __name__ == "__main__":
    main()

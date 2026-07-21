"""Train DC-AE on NAVSIM BEV sketches (annotation GT only)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# repo roots
_REPO = Path(__file__).resolve().parents[2]
_XMIND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_XMIND))

from xmind.data.navsim_sketch_dataset import NavsimSketchDataset, collate_sketch_batch
from xmind.models.dcae import DCAE


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(_XMIND / "configs" / "default.yaml"))
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    dcae_cfg = cfg["dcae"]

    openscene = os.environ.get("OPENSCENE_DATA_ROOT", data_cfg["openscene_data_root"])
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT", data_cfg["nuplan_maps_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = maps_root

    max_scenes = args.max_scenes if args.max_scenes is not None else data_cfg.get("max_scenes")

    dataset = NavsimSketchDataset(
        openscene_data_root=openscene,
        nuplan_maps_root=maps_root,
        split=data_cfg["train_split"],
        num_history_frames=data_cfg["num_history_frames"],
        num_future_frames=data_cfg["num_future_frames"],
        frame_interval=data_cfg.get("frame_interval", 1),
        has_route=data_cfg.get("has_route", True),
        max_scenes=max_scenes,
        sketch_frames=sketch_cfg["num_frames"],
        sketch_height=sketch_cfg["height"],
        sketch_width=sketch_cfg["width"],
        pixel_size=sketch_cfg["pixel_size"],
        bev_radius=sketch_cfg["bev_radius"],
        require_cameras=data_cfg.get("require_cameras", True),
        load_cameras=True,
        apply_fov_mask=True,
        fov_scale=float(data_cfg.get("fov_scale", 1.6)),
    )
    loader = DataLoader(
        dataset,
        batch_size=dcae_cfg["batch_size"],
        shuffle=True,
        num_workers=dcae_cfg["num_workers"],
        collate_fn=collate_sketch_batch,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = DCAE(
        in_channels=dcae_cfg["in_channels"],
        latent_channels=dcae_cfg["latent_channels"],
        latent_h=dcae_cfg["latent_h"],
        latent_w=dcae_cfg["latent_w"],
        base_channels=dcae_cfg["base_channels"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=dcae_cfg["lr"])

    save_dir = Path(dcae_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(dcae_cfg["max_epochs"]):
        model.train()
        running = 0.0
        n = 0
        pbar = tqdm(loader, desc=f"dcae epoch {epoch}")
        for batch in pbar:
            sketch = batch["sketch"].to(device)
            _, recon = model(sketch)
            b, c, t, h, w = sketch.shape
            target = sketch.reshape(b, c * t, h, w)
            loss = F.mse_loss(recon, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * b
            n += b
            pbar.set_postfix(loss=loss.item())

        avg = running / max(n, 1)
        print(f"[dcae] epoch={epoch} loss={avg:.6f}")
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "cfg": {"dcae": dcae_cfg, "sketch": sketch_cfg},
            "loss": avg,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if avg < best_loss:
            best_loss = avg
            torch.save(ckpt, save_dir / "best.pt")
            print(f"[dcae] saved best -> {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

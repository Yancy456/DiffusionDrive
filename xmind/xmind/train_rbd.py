"""Train RBD + layered DDIM world model for BEV sketch prediction."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_REPO = Path(__file__).resolve().parents[2]
_XMIND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_XMIND))

from xmind.data.navsim_sketch_dataset import NavsimSketchDataset, collate_sketch_batch
from xmind.losses import world_model_loss
from xmind.models.dcae import DCAE
from xmind.models.xmind_bev import XMindBEV


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, device: torch.device) -> XMindBEV:
    dcae_cfg = cfg["dcae"]
    rbd_cfg = cfg["rbd"]
    sketch_cfg = cfg["sketch"]

    dcae = DCAE(
        in_channels=dcae_cfg["in_channels"],
        latent_channels=dcae_cfg["latent_channels"],
        latent_h=dcae_cfg["latent_h"],
        latent_w=dcae_cfg["latent_w"],
        base_channels=dcae_cfg["base_channels"],
    )
    ckpt_path = Path(rbd_cfg["dcae_ckpt"])
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        dcae.load_state_dict(ckpt["model"])
        print(f"Loaded DC-AE from {ckpt_path}")
    else:
        print(f"WARNING: DC-AE ckpt not found at {ckpt_path}, training with random AE")

    model = XMindBEV(
        dcae=dcae,
        embed_dim=rbd_cfg["embed_dim"],
        num_heads=rbd_cfg["num_heads"],
        num_blocks=rbd_cfg["num_blocks"],
        ffn_dim=rbd_cfg["ffn_dim"],
        dropout=rbd_cfg["dropout"],
        num_train_timesteps=rbd_cfg["num_train_timesteps"],
        timesteps=rbd_cfg["timesteps"],
        ddim_eta=float(rbd_cfg.get("ddim_eta", 0.0)),
        image_arch=rbd_cfg["image_arch"],
        image_pretrained_path=rbd_cfg.get("image_pretrained_path"),
        status_dim=rbd_cfg["status_dim"],
        freeze_dcae=rbd_cfg.get("freeze_dcae", True),
        sketch_hw=(sketch_cfg["height"], sketch_cfg["width"]),
    )
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(_XMIND / "configs" / "default.yaml"))
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    rbd_cfg = cfg["rbd"]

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
    )
    loader = DataLoader(
        dataset,
        batch_size=rbd_cfg["batch_size"],
        shuffle=True,
        num_workers=rbd_cfg["num_workers"],
        collate_fn=collate_sketch_batch,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = build_model(cfg, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rbd_cfg["lr"])

    save_dir = Path(rbd_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(rbd_cfg["max_epochs"]):
        model.train()
        if rbd_cfg.get("freeze_dcae", True):
            model.dcae.eval()
        running = 0.0
        n = 0
        pbar = tqdm(loader, desc=f"rbd epoch {epoch}")
        for batch in pbar:
            camera = batch["camera"].to(device)
            status = batch["status"].to(device)
            sketch = batch["sketch"].to(device)
            out = model.forward_train(camera, status, sketch)
            loss = world_model_loss(
                out["loss_eps"],
                out["loss_img"],
                lambda_eps=rbd_cfg["lambda_eps"],
                lambda_img=rbd_cfg["lambda_img"],
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            b = camera.shape[0]
            running += loss.item() * b
            n += b
            pbar.set_postfix(loss=loss.item(), eps=out["loss_eps"].item(), img=out["loss_img"].item())

        avg = running / max(n, 1)
        print(f"[rbd] epoch={epoch} loss={avg:.6f}")
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "cfg": cfg,
            "loss": avg,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if avg < best_loss:
            best_loss = avg
            torch.save(ckpt, save_dir / "best.pt")
            print(f"[rbd] saved best -> {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

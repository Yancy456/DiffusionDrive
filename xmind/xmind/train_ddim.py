"""Train front-camera DDIM world model for BEV sketch prediction."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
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


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def build_model(cfg: dict, device: torch.device) -> XMindBEV:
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
    ckpt_path = Path(ddim_cfg["dcae_ckpt"])
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        dcae.load_state_dict(ckpt["model"])
        print(f"Loaded DC-AE from {ckpt_path}")
    else:
        print(f"WARNING: DC-AE ckpt not found at {ckpt_path}, training with random AE")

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
        freeze_dcae=ddim_cfg["freeze_dcae"],
        sketch_hw=(sketch_cfg["height"], sketch_cfg["width"]),
    )
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(_XMIND / "configs" / "default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    ddim_cfg = cfg["ddim"]

    openscene = os.environ.get("OPENSCENE_DATA_ROOT", data_cfg["openscene_data_root"])
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT", data_cfg["nuplan_maps_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = maps_root

    max_scenes = ddim_cfg["max_scenes"]
    batch_size = ddim_cfg["batch_size"]
    device = torch.device(ddim_cfg["device"])
    use_amp = bool(ddim_cfg["amp"]) and device.type == "cuda"
    n_gpu = torch.cuda.device_count() if device.type == "cuda" else 0
    loader_batch_size = batch_size * max(n_gpu, 1)

    dataset = NavsimSketchDataset(
        openscene_data_root=openscene,
        nuplan_maps_root=maps_root,
        split=data_cfg["train_split"],
        num_history_frames=data_cfg["num_history_frames"],
        num_future_frames=data_cfg["num_future_frames"],
        frame_interval=data_cfg["frame_interval"],
        has_route=data_cfg["has_route"],
        max_scenes=max_scenes,
        sketch_frames=sketch_cfg["num_frames"],
        sketch_height=sketch_cfg["height"],
        sketch_width=sketch_cfg["width"],
        pixel_size=sketch_cfg["pixel_size"],
        bev_radius=sketch_cfg["bev_radius"],
        require_cameras=data_cfg["require_cameras"],
        load_cameras=True,
        apply_fov_mask=True,
        fov_scale=float(data_cfg["fov_scale"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=loader_batch_size,
        shuffle=True,
        num_workers=ddim_cfg["num_workers"],
        collate_fn=collate_sketch_batch,
        pin_memory=True,
    )

    # nearest upsample in DCAE lacks bf16 kernels on torch 2.0 + this CUDA build
    amp_dtype = torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(f"[ddim] amp={use_amp} dtype={amp_dtype if use_amp else torch.float32} device={device}")

    model: nn.Module = build_model(cfg, device)
    if n_gpu > 1:
        model = nn.DataParallel(model)
        print(
            f"[ddim] DataParallel on {n_gpu} GPUs, "
            f"per_gpu_batch={batch_size}, global_batch={loader_batch_size}"
        )
    else:
        print(f"[ddim] single device={device}, batch_size={batch_size}")

    raw = unwrap_model(model)
    params = [p for p in raw.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=ddim_cfg["lr"])

    save_dir = Path(ddim_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    freeze_dcae = ddim_cfg["freeze_dcae"]

    for epoch in range(ddim_cfg["max_epochs"]):
        model.train()
        if freeze_dcae:
            raw.dcae.eval()
        running = 0.0
        n = 0
        pbar = tqdm(loader, desc=f"ddim epoch {epoch}")
        for batch in pbar:
            camera = batch["camera"].to(device, non_blocking=True)
            sketch = batch["sketch"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss_eps, loss_img = model(camera, sketch)
                loss_eps = loss_eps.mean()
                loss_img = loss_img.mean()
                loss = world_model_loss(
                    loss_eps,
                    loss_img,
                    lambda_eps=ddim_cfg["lambda_eps"],
                    lambda_img=ddim_cfg["lambda_img"],
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            b = camera.shape[0]
            running += loss.item() * b
            n += b
            pbar.set_postfix(loss=loss.item(), eps=loss_eps.item(), img=loss_img.item())

        avg = running / max(n, 1)
        print(f"[ddim] epoch={epoch} loss={avg:.6f}")
        ckpt = {
            "epoch": epoch,
            "model": raw.state_dict(),
            "cfg": cfg,
            "loss": avg,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if avg < best_loss:
            best_loss = avg
            torch.save(ckpt, save_dir / "best.pt")
            print(f"[ddim] saved best -> {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

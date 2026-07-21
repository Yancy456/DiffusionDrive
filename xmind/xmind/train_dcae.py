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
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    sketch_cfg = cfg["sketch"]
    dcae_cfg = cfg["dcae"]

    openscene = os.environ.get("OPENSCENE_DATA_ROOT", data_cfg["openscene_data_root"])
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT", data_cfg["nuplan_maps_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = maps_root

    max_scenes = dcae_cfg["max_scenes"]
    batch_size = dcae_cfg["batch_size"]
    device = torch.device(dcae_cfg["device"])
    use_amp = bool(dcae_cfg["amp"]) and device.type == "cuda"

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
        batch_size=batch_size,
        shuffle=True,
        num_workers=dcae_cfg["num_workers"],
        collate_fn=collate_sketch_batch,
        pin_memory=True,
    )

    # nearest upsample in DCAE lacks bf16 kernels on torch 2.0 + this CUDA build
    amp_dtype = torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(f"[dcae] amp={use_amp} dtype={amp_dtype if use_amp else torch.float32} device={device}")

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
            sketch = batch["sketch"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, recon = model(sketch)
                b, c, t, h, w = sketch.shape
                target = sketch.reshape(b, c * t, h, w)
                loss = F.mse_loss(recon, target)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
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

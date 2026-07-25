#!/usr/bin/env python3
"""Launch DifFUSER distributed training from configs/run/*.yaml."""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

from config_loader import load_mmcv_config, load_yaml


def infer_num_gpus(cuda_visible_devices: str) -> int:
    devices = [
        device.strip()
        for device in cuda_visible_devices.split(",")
        if device.strip()
    ]
    if not devices:
        raise ValueError(
            f"Invalid cuda_visible_devices: {cuda_visible_devices!r}"
        )
    return len(devices)


def build_train_config(script_root: Path, run_cfg: dict) -> Path:
    model_config = run_cfg["model_config"]
    cfg = load_mmcv_config(str(script_root / model_config))

    num_gpus = infer_num_gpus(run_cfg["cuda_visible_devices"])
    samples_per_gpu = run_cfg["samples_per_gpu"]
    total_batch = num_gpus * samples_per_gpu
    optimizer_lr = 1.0e-4 * total_batch / 32.0

    old_train = copy.deepcopy(cfg.data.train)
    cfg.data.train = {
        "type": "MaxSamplesDataset",
        "max_samples": run_cfg["max_train_samples"],
        "dataset": old_train,
    }
    cfg.data.samples_per_gpu = samples_per_gpu
    cfg.data.workers_per_gpu = run_cfg["workers_per_gpu"]
    cfg.data.val.load_interval = run_cfg["val_load_interval"]
    cfg.data.test.load_interval = run_cfg["val_load_interval"]

    max_epochs = run_cfg["max_epochs"]
    cfg.max_epochs = max_epochs
    cfg.runner.max_epochs = max_epochs
    cfg.optimizer.lr = optimizer_lr

    if run_cfg["load_from"] is not None:
        cfg.load_from = run_cfg["load_from"]
    if run_cfg["resume_from"] is not None:
        cfg.resume_from = run_cfg["resume_from"]
    elif run_cfg["auto_resume"]:
        run_dir = script_root / run_cfg["run_dir"]
        checkpoints = sorted(run_dir.glob("epoch_*.pth"))
        if checkpoints:
            latest = checkpoints[-1].relative_to(script_root)
            cfg.resume_from = str(latest)
            print(f"Auto-resume from {latest}", file=sys.stderr)

    if not run_cfg["validate_during_train"]:
        if "evaluation" in cfg:
            del cfg["evaluation"]

    run_dir = script_root / run_cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    train_config_path = run_dir / "train_launch.yaml"
    cfg.dump(str(train_config_path))
    return train_config_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        required=True,
        help="Run config yaml, e.g. configs/run/train_bev_agents.yaml",
    )
    args = parser.parse_args()

    script_root = Path(__file__).resolve().parents[1]
    run_cfg_path = Path(args.config)
    if not run_cfg_path.is_absolute():
        run_cfg_path = script_root / run_cfg_path
    run_cfg = load_yaml(str(run_cfg_path))

    train_config_path = build_train_config(script_root, run_cfg)

    cuda_visible_devices = run_cfg["cuda_visible_devices"]
    num_gpus = infer_num_gpus(cuda_visible_devices)
    run_dir = run_cfg["run_dir"]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    train_cmd = [
        "torchpack",
        "dist-run",
        "-np",
        str(num_gpus),
        "python",
        "train_eval/train.py",
        str(train_config_path.relative_to(script_root)),
        "--run-dir",
        run_dir,
    ]
    if not run_cfg["validate_during_train"]:
        train_cmd.append("--no-validate")

    print("Launching:", " ".join(train_cmd), file=sys.stderr)
    subprocess.run(train_cmd, cwd=str(script_root), env=env, check=True)


if __name__ == "__main__":
    main()

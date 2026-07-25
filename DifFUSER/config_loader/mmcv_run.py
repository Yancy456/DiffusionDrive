"""Build mmcv launch configs from configs/run/*.yaml."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

from mmcv import Config

from config_loader import load_mmcv_config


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


def get_nested(overrides: dict, dotted_key: str) -> Any:
    if dotted_key in overrides:
        return overrides[dotted_key]
    parts = dotted_key.split(".")
    current = overrides
    for part in parts:
        if not isinstance(current, dict):
            raise KeyError(
                f"mmcv_overrides missing {dotted_key!r} (failed at {part!r})"
            )
        if part not in current:
            raise KeyError(f"mmcv_overrides missing {dotted_key!r}")
        current = current[part]
    return current


def apply_mmcv_overrides(cfg: Config, overrides: dict) -> None:
    if overrides:
        cfg.merge_from_dict(overrides)


def inject_scaled_lr(
    overrides: dict,
    lr_scale: dict,
    num_gpus: int,
) -> None:
    base_lr = lr_scale["base_lr"]
    reference_total_batch = lr_scale["reference_total_batch"]
    samples_per_gpu = get_nested(overrides, "data.samples_per_gpu")
    total_batch = num_gpus * samples_per_gpu
    lr = base_lr * total_batch / reference_total_batch
    if "optimizer" not in overrides:
        overrides["optimizer"] = {}
    optimizer = overrides["optimizer"]
    if not isinstance(optimizer, dict):
        raise ValueError(
            "mmcv_overrides.optimizer must be a mapping when using lr_scale"
        )
    optimizer["lr"] = lr


def wrap_train_max_samples(cfg: Config, max_samples: int) -> None:
    old_train = copy.deepcopy(cfg.data.train)
    cfg.data.train = {
        "type": "MaxSamplesDataset",
        "max_samples": max_samples,
        "dataset": old_train,
    }


def find_latest_checkpoint(
    run_dir: Path,
    pattern: str = "epoch_*.pth",
) -> Path:
    checkpoints = sorted(run_dir.glob(pattern))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints matching {pattern} under {run_dir}"
        )
    return checkpoints[-1]


def apply_checkpoint_policy(
    cfg: Config,
    script_root: Path,
    run_cfg: dict,
) -> None:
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


def apply_validation_policy(cfg: Config, run_cfg: dict) -> None:
    if not run_cfg["validate_during_train"]:
        if "evaluation" in cfg:
            del cfg["evaluation"]


def build_train_launch_config(script_root: Path, run_cfg: dict) -> Path:
    """Load model_config, apply hooks + mmcv_overrides, dump train_launch.yaml."""
    model_config = run_cfg["model_config"]
    cfg = load_mmcv_config(str(script_root / model_config))

    num_gpus = infer_num_gpus(run_cfg["cuda_visible_devices"])
    overrides = copy.deepcopy(run_cfg["mmcv_overrides"])
    inject_scaled_lr(overrides, run_cfg["lr_scale"], num_gpus)
    wrap_train_max_samples(cfg, run_cfg["max_train_samples"])
    apply_mmcv_overrides(cfg, overrides)
    apply_checkpoint_policy(cfg, script_root, run_cfg)
    apply_validation_policy(cfg, run_cfg)

    run_dir = script_root / run_cfg["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    train_config_path = run_dir / "train_launch.yaml"
    cfg.dump(str(train_config_path))
    return train_config_path

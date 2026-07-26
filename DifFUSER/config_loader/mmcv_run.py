"""Build mmcv launch configs from configs/run/*.yaml."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any, Optional

from mmcv import Config
from mmcv.utils.config import ConfigDict

from config_loader import load_mmcv_config


def _to_plain(obj: Any) -> Any:
    """Recursively convert ConfigDict to plain dict/list for YAML dump."""
    if isinstance(obj, ConfigDict):
        return {key: _to_plain(obj[key]) for key in obj}
    if isinstance(obj, dict):
        return {key: _to_plain(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_to_plain(item) for item in obj)
    return obj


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
    old_train = _to_plain(cfg.data.train)
    cfg.data.train = {
        "type": "MaxSamplesDataset",
        "max_samples": max_samples,
        "dataset": old_train,
    }


def _read_latest_subdir(experiment_root: Path) -> Optional[str]:
    latest_file = experiment_root / "latest.txt"
    if not latest_file.is_file():
        return None
    name = latest_file.read_text(encoding="utf-8").strip()
    if not name:
        return None
    return name


def resolve_run_directory(script_root: Path, run_cfg: dict) -> Path:
    """Return work_dir for this launch; may create a timestamp subdir under run_dir."""
    experiment_root = script_root / run_cfg["run_dir"]
    experiment_root.mkdir(parents=True, exist_ok=True)
    if not run_cfg["new_run_per_launch"]:
        return experiment_root

    run_subdir = run_cfg["run_subdir"]
    if run_subdir is None:
        run_subdir = time.strftime("%Y%m%d_%H%M%S")
    effective = experiment_root / run_subdir
    effective.mkdir(parents=True, exist_ok=True)
    (experiment_root / "latest.txt").write_text(f"{run_subdir}\n", encoding="utf-8")
    return effective


def resolve_eval_run_directory(script_root: Path, run_cfg: dict) -> Path:
    """Resolve checkpoint/viz directory for eval (latest.txt or explicit subdir)."""
    experiment_root = script_root / run_cfg["run_dir"]
    if not run_cfg["new_run_per_launch"]:
        return experiment_root

    eval_run_subdir = run_cfg["eval_run_subdir"]
    if eval_run_subdir is not None:
        return experiment_root / eval_run_subdir

    latest = _read_latest_subdir(experiment_root)
    if latest is not None:
        return experiment_root / latest
    return experiment_root


def apply_checkpoint_policy(
    cfg: Config,
    script_root: Path,
    run_cfg: dict,
    effective_run_dir: Path,
) -> None:
    if run_cfg["load_from"] is not None:
        cfg.load_from = run_cfg["load_from"]
    if run_cfg["resume_from"] is not None:
        cfg.resume_from = run_cfg["resume_from"]
    elif run_cfg["auto_resume"]:
        checkpoints = sorted(effective_run_dir.glob("epoch_*.pth"))
        if checkpoints:
            latest = checkpoints[-1].relative_to(script_root)
            cfg.resume_from = str(latest)
            print(f"Auto-resume from {latest}", file=sys.stderr)


def apply_validation_policy(cfg: Config, run_cfg: dict) -> None:
    if not run_cfg["validate_during_train"]:
        cfg._cfg_dict.pop("evaluation", None)


def build_train_launch_config(script_root: Path, run_cfg: dict) -> tuple[Path, Path]:
    """Load model_config, apply hooks + mmcv_overrides, dump train_launch.yaml."""
    effective_run_dir = resolve_run_directory(script_root, run_cfg)

    model_config = run_cfg["model_config"]
    cfg = load_mmcv_config(str(script_root / model_config))

    num_gpus = infer_num_gpus(run_cfg["cuda_visible_devices"])
    overrides = copy.deepcopy(run_cfg["mmcv_overrides"])
    inject_scaled_lr(overrides, run_cfg["lr_scale"], num_gpus)
    wrap_train_max_samples(cfg, run_cfg["max_train_samples"])
    apply_mmcv_overrides(cfg, overrides)
    apply_checkpoint_policy(cfg, script_root, run_cfg, effective_run_dir)
    apply_validation_policy(cfg, run_cfg)

    train_config_path = effective_run_dir / "train_launch.yaml"
    plain_cfg = Config(_to_plain(cfg._cfg_dict), filename=cfg.filename)
    plain_cfg.dump(str(train_config_path))
    return train_config_path, effective_run_dir

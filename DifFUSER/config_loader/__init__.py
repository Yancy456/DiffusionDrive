"""Config loading helpers for DifFUSER train/eval scripts."""

from __future__ import annotations

from typing import Optional, Sequence

import yaml
from mmcv import Config
from torchpack.utils.config import configs

from mmdet3d.utils import recursive_eval

__all__ = [
    "load_yaml",
    "load_mmcv_config",
    "apply_mmcv_overrides",
    "build_train_launch_config",
    "infer_num_gpus",
    "resolve_run_directory",
    "resolve_eval_run_directory",
]


def load_yaml(path: str) -> dict:
    with open(path, "r") as file:
        return yaml.safe_load(file)


def load_mmcv_config(
    path: str,
    opts: Optional[Sequence[str]] = None,
) -> Config:
    path = str(path)
    configs.load(path, recursive=True)
    if opts:
        configs.update(opts)
    return Config(recursive_eval(configs), filename=path)


from config_loader.mmcv_run import (  # noqa: E402
    apply_mmcv_overrides,
    build_train_launch_config,
    infer_num_gpus,
    resolve_eval_run_directory,
    resolve_run_directory,
)

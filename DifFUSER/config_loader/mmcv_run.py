"""根据 ``configs/run/*.yaml`` 组装一次训练启动用的 mmcv 配置。

流程概要：
1. 解析/创建本次 run 目录（时间戳子目录 + ``latest.txt``）；
2. 加载 ``model_config``，应用 lr 缩放、max_samples、mmcv_overrides；
3. 按策略处理 validation；
4. 将最终配置 dump 为 ``train_launch.yaml`` 供训练入口使用。
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from mmcv import Config
from mmcv.utils.config import ConfigDict

from config_loader import load_mmcv_config


def _to_plain(obj: Any) -> Any:
    """递归把 ConfigDict 转成普通 dict/list，便于 YAML dump。"""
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
    """从 ``CUDA_VISIBLE_DEVICES`` 风格字符串推断 GPU 数量。

    例如 ``\"0,1,2,3\"`` -> 4；空串或仅空白会抛 ``ValueError``。
    """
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
    """按点分路径从 overrides 取值，也支持整段 key 直接存在于顶层。

    例如 ``\"data.samples_per_gpu\"`` 会依次查找 ``overrides[\"data\"][\"samples_per_gpu\"]``；
    若顶层已有同名完整 key，则优先返回该值。
    """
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
    """将 run YAML 中的 ``mmcv_overrides`` merge 进 mmcv Config（原地修改）。"""
    if overrides:
        cfg.merge_from_dict(overrides)


def inject_scaled_lr(
    overrides: dict,
    lr_scale: dict,
    num_gpus: int,
) -> None:
    """按总 batch 相对参考 batch 线性缩放学习率，写入 ``overrides[\"optimizer\"][\"lr\"]``。

    公式：``lr = base_lr * (num_gpus * samples_per_gpu) / reference_total_batch``。
    """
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
    """用 ``MaxSamplesDataset`` 包裹训练集，限制每个 epoch 最多使用的样本数。"""
    old_train = _to_plain(cfg.data.train)
    cfg.data.train = {
        "type": "MaxSamplesDataset",
        "max_samples": max_samples,
        "dataset": old_train,
    }


def resolve_run_directory(script_root: Path, run_cfg: dict) -> Path:
    """解析本次训练的 ``work_dir``：在 ``run_dir`` 下创建子目录并写入 ``latest.txt``。

    ``run_subdir`` 缺省为当前时间戳；续训时可显式指定已有子目录名。
    """
    experiment_root = script_root / run_cfg["run_dir"]
    experiment_root.mkdir(parents=True, exist_ok=True)

    run_subdir = run_cfg["run_subdir"]
    if run_subdir is None:
        run_subdir = time.strftime("%Y%m%d_%H%M%S")
    effective = experiment_root / run_subdir
    effective.mkdir(parents=True, exist_ok=True)
    (experiment_root / "latest.txt").write_text(f"{run_subdir}\n", encoding="utf-8")
    return effective


def apply_validation_policy(cfg: Config, run_cfg: dict) -> None:
    """训练中不验证时，去掉 Config 里的 ``evaluation`` 段。"""
    if not run_cfg["validate_during_train"]:
        cfg._cfg_dict.pop("evaluation", None)


def build_train_launch_config(script_root: Path, run_cfg: dict) -> tuple[Path, Path]:
    """从 run YAML 生成最终训练配置并落盘。

    Returns:
        ``(train_launch.yaml 路径, 本次 effective work_dir)``。
    """
    effective_run_dir = resolve_run_directory(script_root, run_cfg)

    model_config = run_cfg["model_config"]
    cfg = load_mmcv_config(str(script_root / model_config))

    overrides = copy.deepcopy(run_cfg["mmcv_overrides"])
    if "lr_scale" in run_cfg and run_cfg["lr_scale"] is not None:
        num_gpus = infer_num_gpus(run_cfg["cuda_visible_devices"])
        inject_scaled_lr(overrides, run_cfg["lr_scale"], num_gpus)
    wrap_train_max_samples(cfg, run_cfg["max_train_samples"])
    apply_mmcv_overrides(cfg, overrides)
    apply_validation_policy(cfg, run_cfg)

    train_config_path = effective_run_dir / "train_launch.yaml"
    plain_cfg = Config(_to_plain(cfg._cfg_dict), filename=cfg.filename)
    plain_cfg.dump(str(train_config_path))
    return train_config_path, effective_run_dir

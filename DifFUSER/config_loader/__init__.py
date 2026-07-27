"""DifFUSER 训练/评测脚本的配置加载入口。

对外暴露 YAML 读取、mmcv Config 构建，以及 run YAML 相关的启动目录解析与覆盖应用。
实现细节见 ``config_loader.mmcv_run``。
"""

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
]


def load_yaml(path: str) -> dict:
    """读取普通 YAML（如 ``configs/run/*.yaml``），返回 dict。"""
    with open(path, "r") as file:
        return yaml.safe_load(file)


def load_mmcv_config(
    path: str,
    opts: Optional[Sequence[str]] = None,
) -> Config:
    """按 torchpack 递归规则加载 mmcv 模型配置，并可选应用命令行式覆盖。

    Args:
        path: 模型 YAML 路径（支持 ``_base_`` 等递归引用）。
        opts: 形如 ``key=value`` 的覆盖项列表；为 None 时不做额外更新。

    Returns:
        经 ``recursive_eval`` 求值后的 ``mmcv.Config``。
    """
    path = str(path)
    configs.load(path, recursive=True)
    if opts:
        configs.update(opts)
    return Config(recursive_eval(configs), filename=path)


from config_loader.mmcv_run import (  # noqa: E402
    apply_mmcv_overrides,
    build_train_launch_config,
    infer_num_gpus,
    resolve_run_directory,
)

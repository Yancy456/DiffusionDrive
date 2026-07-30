#!/usr/bin/env python3
"""Launch DifFUSER distributed training from configs/run/*.yaml."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from config_loader import build_train_launch_config, infer_num_gpus, load_yaml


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

    train_config_path, effective_run_dir = build_train_launch_config(
        script_root, run_cfg
    )

    cuda_visible_devices = run_cfg["cuda_visible_devices"]
    num_gpus = infer_num_gpus(cuda_visible_devices)
    run_dir = effective_run_dir.relative_to(script_root).as_posix()
    print(f"Effective run dir: {run_dir}", file=sys.stderr)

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

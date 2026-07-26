#!/usr/bin/env python3
"""Evaluate latest checkpoint and render comparison visuals."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import yaml

from config_loader import load_yaml, resolve_eval_run_directory


def latest_checkpoint(run_dir: Path) -> Path:
    pattern = str(run_dir / "epoch_*.pth")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No checkpoints under {run_dir}")
    return Path(paths[-1])


def resolve_eval_gpu(run_cfg: dict) -> str:
    eval_devices = run_cfg["eval_cuda_visible_devices"]
    if eval_devices is not None:
        return str(eval_devices)
    return run_cfg["cuda_visible_devices"].split(",")[0].strip()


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

    effective_run_dir = resolve_eval_run_directory(script_root, run_cfg)
    checkpoint = latest_checkpoint(effective_run_dir)
    eval_out_dir = effective_run_dir / run_cfg["eval_out_dir"]
    model_config = run_cfg["model_config"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = resolve_eval_gpu(run_cfg)

    eval_workers = run_cfg["eval_workers_per_gpu"]
    eval_max_samples = run_cfg["eval_max_samples"]
    test_cmd = [
        "torchpack",
        "dist-run",
        "-np",
        "1",
        "python",
        "train_eval/test.py",
        model_config,
        str(checkpoint.relative_to(script_root)),
        "--eval",
        "map",
        "--max-samples",
        str(eval_max_samples),
        "--cfg-options",
        f"data.workers_per_gpu={eval_workers}",
    ]
    print("Evaluating:", " ".join(test_cmd), file=sys.stderr)
    subprocess.run(test_cmd, cwd=str(script_root), env=env, check=True)

    viz_cfg = {
        "model_config": model_config,
        "checkpoint": str(checkpoint.relative_to(script_root)),
        "split": run_cfg["eval_split"],
        "out_dir": str(eval_out_dir.relative_to(script_root)),
        "max_samples": run_cfg["eval_max_samples"],
        "map_score": run_cfg["eval_map_score"],
        "workers_per_gpu": run_cfg["eval_workers_per_gpu"],
        "seed": 0,
        "sample_stride": 200,
        "camera_thumb_h": 180,
        "panel_size": 400,
        "draw_gt_boxes": True,
        "viz_modality_bev": True,
    }
    viz_cfg_path = effective_run_dir / "eval_viz.yaml"
    with open(viz_cfg_path, "w") as file:
        yaml.safe_dump(viz_cfg, file, sort_keys=False)

    viz_cmd = [
        "torchpack",
        "dist-run",
        "-np",
        "1",
        "python",
        "train_eval/viz_compare.py",
        "--config",
        str(viz_cfg_path.relative_to(script_root)),
    ]
    print("Visualizing:", " ".join(viz_cmd), file=sys.stderr)
    subprocess.run(viz_cmd, cwd=str(script_root), env=env, check=True)


if __name__ == "__main__":
    main()

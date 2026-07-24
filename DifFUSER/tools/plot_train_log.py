#!/usr/bin/env python3
"""Plot training curves from mmcv .log.json into PNG summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


LOSS_KEYS = [
    "loss",
    "noise_loss",
    "map/drivable_area/focal",
    "map/ped_crossing/focal",
    "map/divider/focal",
    "map/vehicle/focal",
    "map/pedestrian/focal",
    "map/ego/focal",
]

METRIC_KEYS = [
    "map/mean/iou@max",
    "map/drivable_area/iou@max",
    "map/ped_crossing/iou@max",
    "map/divider/iou@max",
    "map/vehicle/iou@max",
    "map/pedestrian/iou@max",
    "map/ego/iou@max",
]


def load_run_config(path: str) -> dict:
    with open(path, "r") as file:
        return yaml.safe_load(file)


def find_log_json(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("*.log.json"))
    if not candidates:
        raise FileNotFoundError(f"No .log.json found under {run_dir}")
    return candidates[-1]


def load_log_records(log_json: Path) -> list:
    records = []
    with open(log_json, "r") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def plot_group(records: list, keys: list, title: str, out_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(12, 6))
    plotted = False
    for key in keys:
        xs = []
        ys = []
        for record in records:
            if key not in record:
                continue
            xs.append(record["epoch"])
            ys.append(record[key])
        if not xs:
            continue
        axis.plot(xs, ys, marker="o", linewidth=1.5, label=key)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    axis.set_title(title)
    axis.set_xlabel("epoch")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        required=True,
        help="Run config yaml containing run_dir",
    )
    args = parser.parse_args()

    run_cfg = load_run_config(args.config)
    run_dir = Path(run_cfg["run_dir"])
    log_json = find_log_json(run_dir)
    records = load_log_records(log_json)
    plot_dir = run_dir / "plots"
    plot_group(records, LOSS_KEYS, "Training Losses", plot_dir / "losses.png")
    plot_group(records, METRIC_KEYS, "Validation mIoU", plot_dir / "map_iou.png")
    print(f"Saved plots to {plot_dir} from {log_json}")


if __name__ == "__main__":
    main()

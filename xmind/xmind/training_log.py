"""CSV and plot export for training metrics."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOSS_FIELDS = [
    "epoch",
    "train_loss",
    "train_eps",
    "train_img",
    "val_loss",
    "val_eps",
    "val_img",
]


def read_loss_history(csv_path: Path) -> List[Dict[str, float]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", newline="") as f:
        return [{k: float(row[k]) for k in LOSS_FIELDS} for row in csv.DictReader(f)]


def append_loss_row(csv_path: Path, row: Dict[str, float]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.is_file()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOSS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: f"{row[k]:.8f}" for k in LOSS_FIELDS})


def plot_loss_curves(csv_path: Path, out_path: Path) -> None:
    rows = read_loss_history(csv_path)
    if not rows:
        return

    epochs = [int(r["epoch"]) for r in rows]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    specs = [
        ("loss", "Total loss"),
        ("eps", "ε loss"),
        ("img", "Image recon loss"),
    ]
    for ax, (key, title) in zip(axes, specs):
        train_vals = [r[f"train_{key}"] for r in rows]
        val_vals = [r[f"val_{key}"] for r in rows]
        ax.plot(epochs, train_vals, marker="o", label="train")
        ax.plot(epochs, val_vals, marker="s", label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

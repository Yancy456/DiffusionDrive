#!/usr/bin/env python3
"""DifFUSER inference viz: cameras + lidar input, GT map, Pred map."""

import argparse
import copy
import io
import os
import subprocess
from pathlib import Path


def _select_gpu_most_free_memory() -> None:
    """若未设置 CUDA_VISIBLE_DEVICES，则选用显存空闲最多的 GPU。"""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != "":
        return
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    best_idx = None
    best_free = -1
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        idx = int(parts[0])
        free_mb = int(parts[1])
        if free_mb > best_free:
            best_free = free_mb
            best_idx = idx
    if best_idx is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
        print(f"[viz_compare] CUDA_VISIBLE_DEVICES={best_idx} (free {best_free} MiB)", flush=True)


_select_gpu_most_free_memory()

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch
from mmcv.parallel import MMDistributedDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from torch.utils.data import Subset
from torchpack import distributed as dist
from tqdm import tqdm

from config_loader import load_mmcv_config, load_yaml, resolve_run_directory
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.core.utils.visualize import MAP_PALETTE, OBJECT_PALETTE
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model


def put_title(image, title, bar_h=32):
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (30, 30, 30), -1)
    cv2.putText(
        out,
        title,
        (10, bar_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def resize_h(image, height):
    h, w = image.shape[:2]
    if h == height:
        return image
    new_w = max(1, int(round(w * height / h)))
    return cv2.resize(image, (new_w, height), interpolation=cv2.INTER_AREA)


def resize_square(image, size):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def hstack_images(images, gap=6, gap_color=(255, 255, 255)):
    if not images:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    h = max(im.shape[0] for im in images)
    padded = []
    for im in images:
        if im.shape[0] < h:
            pad = np.full((h - im.shape[0], im.shape[1], 3), gap_color, dtype=np.uint8)
            im = np.vstack([im, pad])
        padded.append(im)
    total_w = sum(im.shape[1] for im in padded) + gap * (len(padded) - 1)
    canvas = np.full((h, total_w, 3), gap_color, dtype=np.uint8)
    x = 0
    for im in padded:
        canvas[:, x : x + im.shape[1]] = im
        x += im.shape[1] + gap
    return canvas


def vstack_images(images, gap=6, gap_color=(255, 255, 255)):
    if not images:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    w = max(im.shape[1] for im in images)
    padded = []
    for im in images:
        if im.shape[1] < w:
            pad = np.full((im.shape[0], w - im.shape[1], 3), gap_color, dtype=np.uint8)
            im = np.hstack([im, pad])
        padded.append(im)
    total_h = sum(im.shape[0] for im in padded) + gap * (len(padded) - 1)
    canvas = np.full((total_h, w, 3), gap_color, dtype=np.uint8)
    y = 0
    for im in padded:
        canvas[y : y + im.shape[0], :] = im
        y += im.shape[0] + gap
    return canvas


def render_map(masks, classes):
    canvas = np.zeros((*masks.shape[-2:], 3), dtype=np.uint8)
    canvas[:] = (240, 240, 240)
    draw_order = [name for name in classes if name != "ego_traj"]
    if "ego_traj" in classes:
        draw_order.append("ego_traj")
    name_to_index = {name: index for index, name in enumerate(classes)}
    for name in draw_order:
        index = name_to_index[name]
        if name in MAP_PALETTE:
            canvas[masks[index], :] = MAP_PALETTE[name]
    return np.ascontiguousarray(np.rot90(canvas, 1))


def draw_boxes_on_camera(image_bgr, bboxes, labels, transform, classes, thickness=2):
    canvas = image_bgr.copy()
    if bboxes is None or len(bboxes) == 0:
        return canvas
    corners = bboxes.corners
    num_bboxes = corners.shape[0]
    coords = np.concatenate(
        [corners.reshape(-1, 3), np.ones((num_bboxes * 8, 1))], axis=-1
    )
    transform = copy.deepcopy(transform).reshape(4, 4)
    coords = coords @ transform.T
    coords = coords.reshape(-1, 8, 4)
    indices = np.all(coords[..., 2] > 0, axis=1)
    coords = coords[indices]
    labels = labels[indices]
    if coords.shape[0] == 0:
        return canvas
    indices = np.argsort(-np.min(coords[..., 2], axis=1))
    coords = coords[indices]
    labels = labels[indices]
    coords = coords.reshape(-1, 4)
    coords[:, 2] = np.clip(coords[:, 2], a_min=1e-5, a_max=1e5)
    coords[:, 0] /= coords[:, 2]
    coords[:, 1] /= coords[:, 2]
    coords = coords[..., :2].reshape(-1, 8, 2)
    for index in range(coords.shape[0]):
        name = classes[int(labels[index])]
        color = OBJECT_PALETTE[name]
        for start, end in [
            (0, 1),
            (0, 3),
            (0, 4),
            (1, 2),
            (1, 5),
            (3, 2),
            (3, 7),
            (4, 5),
            (4, 7),
            (2, 6),
            (5, 6),
            (6, 7),
        ]:
            cv2.line(
                canvas,
                tuple(coords[index, start].astype(np.int32)),
                tuple(coords[index, end].astype(np.int32)),
                color,
                thickness,
                cv2.LINE_AA,
            )
    return canvas


def render_bev_feat(feat, size=400):
    """Visualize BEV feature map as channel-L2 heatmap (JET)."""
    if isinstance(feat, torch.Tensor):
        x = feat.detach().float()
        if x.dim() == 4:
            x = x[0]
        heat = torch.norm(x, dim=0).cpu().numpy()
    else:
        heat = feat
    heat = heat - heat.min()
    denom = heat.max()
    if denom > 0:
        heat = heat / denom
    heat = np.ascontiguousarray(np.rot90(heat, 1))
    heat_u8 = (heat * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return resize_square(color, size)


def attach_bev_feature_hooks(core_model):
    """Capture camera/lidar BEV features during forward."""
    holder = {}
    orig_cam = core_model.extract_camera_features
    orig_lidar = core_model.extract_lidar_features

    def cam_hook(*args, **kwargs):
        feat = orig_cam(*args, **kwargs)
        holder["camera"] = feat.detach()
        return feat

    def lidar_hook(*args, **kwargs):
        feat = orig_lidar(*args, **kwargs)
        holder["lidar"] = feat.detach()
        return feat

    core_model.extract_camera_features = cam_hook
    core_model.extract_lidar_features = lidar_hook
    return holder


def render_lidar(points, xlim, ylim, size=400, bboxes=None, labels=None, classes=None):
    fig = plt.figure(figsize=(4, 4), dpi=size // 4)
    ax = plt.gca()
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1)
    ax.set_axis_off()
    if points is not None and len(points) > 0:
        # downsample for speed
        if points.shape[0] > 80000:
            sel = np.random.RandomState(0).choice(points.shape[0], 80000, replace=False)
            pts = points[sel]
        else:
            pts = points
        ax.scatter(pts[:, 0], pts[:, 1], s=0.15, c="black", linewidths=0)
    if bboxes is not None and len(bboxes) > 0:
        coords = bboxes.corners[:, [0, 3, 7, 4, 0], :2]
        for index in range(coords.shape[0]):
            name = classes[int(labels[index])]
            color = np.array(OBJECT_PALETTE[name]) / 255.0
            ax.plot(
                coords[index, :, 0],
                coords[index, :, 1],
                linewidth=1.5,
                color=color,
            )
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        facecolor=(240 / 255, 240 / 255, 240 / 255),
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close(fig)
    buf.seek(0)
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return resize_square(img, size)


def main():
    dist.init()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    run_cfg = load_yaml(args.config)
    model_config = run_cfg["model_config"]
    checkpoint = run_cfg["checkpoint"]
    split = run_cfg["split"]
    max_samples = int(run_cfg["max_samples"])
    map_score = float(run_cfg["map_score"])
    workers_per_gpu = int(run_cfg["workers_per_gpu"])
    sample_stride = int(run_cfg["sample_stride"])
    camera_thumb_h = int(run_cfg["camera_thumb_h"])
    panel_size = int(run_cfg["panel_size"])
    draw_gt_boxes = bool(run_cfg["draw_gt_boxes"])
    viz_modality_bev = bool(run_cfg["viz_modality_bev"])

    script_root = Path(__file__).resolve().parents[1]
    effective_out = resolve_run_directory(
        script_root,
        {"run_dir": run_cfg["out_dir"], "run_subdir": run_cfg["out_subdir"]},
    )
    out_dir = effective_out.relative_to(script_root).as_posix()
    if dist.is_master():
        print(f"Effective out dir: {out_dir}", flush=True)

    cfg = load_mmcv_config(model_config)
    if not hasattr(cfg, "data"):
        raise ValueError(
            f"model_config must be an MMDet config with data/model "
            f"(e.g. configs/nuscenes/seg/diffuser.yaml), got: {model_config}"
        )

    torch.cuda.set_device(dist.local_rank())

    dataset = build_dataset(cfg.data[split])
    if sample_stride <= 0:
        indices = list(range(min(max_samples, len(dataset))))
    else:
        indices = []
        i = 0
        while len(indices) < max_samples and i < len(dataset):
            indices.append(i)
            i += sample_stride
    dataset = Subset(dataset, indices)

    dataflow = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=workers_per_gpu,
        dist=True,
        shuffle=False,
    )

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, checkpoint, map_location="cpu")
    model = MMDistributedDataParallel(
        model.cuda(),
        device_ids=[torch.cuda.current_device()],
        broadcast_buffers=False,
    )
    model.eval()
    bev_feats = attach_bev_feature_hooks(model.module) if viz_modality_bev else {}

    out_root = Path(out_dir)
    panel_dir = out_root / "panel"
    parts_dir = out_root / "parts"
    panel_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    cam_names = [
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_FRONT_LEFT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]
    xlim = [cfg.point_cloud_range[d] for d in [0, 3]]
    ylim = [cfg.point_cloud_range[d] for d in [1, 4]]

    saved = 0
    for data in tqdm(dataflow, desc="viz_compare"):
        metas = data["metas"].data[0][0]
        name = "{}-{}".format(metas["timestamp"], metas["token"])

        gt_masks = data["gt_masks_bev"].data[0].numpy().astype(bool)
        if viz_modality_bev:
            bev_feats.clear()
        with torch.no_grad():
            outputs = model(**data)
        pred_masks = outputs[0]["masks_bev"].cpu().numpy() >= map_score
        pred_future_masks = outputs[0]["masks_bev_future"]
        if pred_future_masks is not None:
            pred_future_masks = pred_future_masks.numpy() >= map_score
            gt_future_masks = (
                outputs[0]["gt_masks_bev_future"].numpy().astype(bool)
            )
        else:
            gt_future_masks = None

        gt_bboxes = None
        gt_labels = None
        if draw_gt_boxes and "gt_bboxes_3d" in data:
            gt_bboxes = data["gt_bboxes_3d"].data[0][0]
            gt_labels = data["gt_labels_3d"].data[0][0].numpy()
            if not isinstance(gt_bboxes, LiDARInstance3DBoxes):
                gt_bboxes = LiDARInstance3DBoxes(
                    gt_bboxes.tensor, box_dim=gt_bboxes.tensor.shape[-1]
                )

        # cameras
        cam_tiles = []
        filenames = metas["filename"]
        for k, image_path in enumerate(filenames):
            image = mmcv.imread(image_path)
            title = cam_names[k] if k < len(cam_names) else f"CAM_{k}"
            if draw_gt_boxes and gt_bboxes is not None:
                image = draw_boxes_on_camera(
                    image,
                    gt_bboxes,
                    gt_labels,
                    metas["lidar2image"][k],
                    cfg.object_classes,
                )
            # mmcv.imread is BGR; convert to RGB for panel
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tile = put_title(resize_h(image_rgb, camera_thumb_h), f"Input {title}")
            cam_tiles.append(tile)
            mmcv.imwrite(
                cv2.cvtColor(tile, cv2.COLOR_RGB2BGR),
                str(parts_dir / f"{name}_{title}.png"),
            )
        cams_row = hstack_images(cam_tiles)

        # lidar
        points = data["points"].data[0][0].numpy()
        lidar_img = render_lidar(
            points,
            xlim,
            ylim,
            size=panel_size,
            bboxes=gt_bboxes if draw_gt_boxes else None,
            labels=gt_labels if draw_gt_boxes else None,
            classes=cfg.object_classes,
        )
        lidar_img = put_title(lidar_img, "Input LiDAR (+GT boxes)" if draw_gt_boxes else "Input LiDAR")

        gt_img = put_title(resize_square(render_map(gt_masks, cfg.map_classes), panel_size), "GT Map")
        pred_img = put_title(
            resize_square(render_map(pred_masks, cfg.map_classes), panel_size), "Pred Map"
        )

        bottom_tiles = [lidar_img]
        if viz_modality_bev:
            if "camera" not in bev_feats or "lidar" not in bev_feats:
                raise RuntimeError(
                    f"BEV features missing after forward: keys={list(bev_feats.keys())}"
                )
            cam_bev = put_title(
                render_bev_feat(bev_feats["camera"], size=panel_size), "Camera BEV"
            )
            lidar_bev = put_title(
                render_bev_feat(bev_feats["lidar"], size=panel_size), "LiDAR BEV"
            )
            bottom_tiles.extend([cam_bev, lidar_bev])
            mmcv.imwrite(
                cv2.cvtColor(cam_bev, cv2.COLOR_RGB2BGR),
                str(parts_dir / f"{name}_camera_bev.png"),
            )
            mmcv.imwrite(
                cv2.cvtColor(lidar_bev, cv2.COLOR_RGB2BGR),
                str(parts_dir / f"{name}_lidar_bev.png"),
            )
        bottom_tiles.extend([gt_img, pred_img])
        bottom = hstack_images(bottom_tiles)
        rows = [cams_row, bottom]

        if pred_future_masks is not None:
            future_tiles = []
            for step in range(pred_future_masks.shape[0]):
                horizon = 0.5 * (step + 1)
                future_gt = put_title(
                    resize_square(
                        render_map(gt_future_masks[step], cfg.map_classes),
                        panel_size,
                    ),
                    f"GT t+{horizon:.1f}s",
                )
                future_pred = put_title(
                    resize_square(
                        render_map(pred_future_masks[step], cfg.map_classes),
                        panel_size,
                    ),
                    f"Pred t+{horizon:.1f}s",
                )
                future_tiles.extend([future_gt, future_pred])
                mmcv.imwrite(
                    cv2.cvtColor(future_gt, cv2.COLOR_RGB2BGR),
                    str(parts_dir / f"{name}_gt_future_{step + 1}.png"),
                )
                mmcv.imwrite(
                    cv2.cvtColor(future_pred, cv2.COLOR_RGB2BGR),
                    str(parts_dir / f"{name}_pred_future_{step + 1}.png"),
                )
            rows.append(hstack_images(future_tiles))

        # match widths
        target_w = max(row.shape[1] for row in rows)
        for index, row in enumerate(rows):
            if row.shape[1] < target_w:
                pad = np.full(
                    (row.shape[0], target_w - row.shape[1], 3),
                    255,
                    dtype=np.uint8,
                )
                rows[index] = np.hstack([row, pad])

        panel = vstack_images(rows)
        panel_path = str(panel_dir / f"{name}_panel.png")
        mmcv.imwrite(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), panel_path)

        mmcv.imwrite(cv2.cvtColor(lidar_img, cv2.COLOR_RGB2BGR), str(parts_dir / f"{name}_lidar.png"))
        mmcv.imwrite(cv2.cvtColor(gt_img, cv2.COLOR_RGB2BGR), str(parts_dir / f"{name}_gt_map.png"))
        mmcv.imwrite(cv2.cvtColor(pred_img, cv2.COLOR_RGB2BGR), str(parts_dir / f"{name}_pred_map.png"))

        saved += 1
        print(f"[saved {saved}/{len(indices)}] {panel_path}", flush=True)

    if dist.is_master():
        print(f"Done. Panels: {panel_dir}", flush=True)
    # avoid torch/mpi teardown segfault
    os._exit(0)


if __name__ == "__main__":
    main()

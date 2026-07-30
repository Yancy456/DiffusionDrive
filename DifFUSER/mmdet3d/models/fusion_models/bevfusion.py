from typing import Any, Dict
import time

import torch
from mmcv.runner import auto_fp16, force_fp32
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.builder import (
    build_backbone,
    build_fuser,
    build_head,
    build_neck,
    build_vtransform,
)
from mmdet3d.ops import Voxelization, DynamicScatter
from mmdet3d.models import FUSIONMODELS
from mmdet3d.models.world_models import FutureSketchDiffuser, LatentWorldModel


from .base import Base3DFusionModel
COUNT_FLOPS = False

__all__ = ["BEVFusion"]


@FUSIONMODELS.register_module()
class BEVFusion(Base3DFusionModel):
    def __init__(
        self,
        encoders: Dict[str, Any],
        fuser: Dict[str, Any],
        decoder: Dict[str, Any],
        heads: Dict[str, Any],
        future_pred=None,
        **kwargs,
    ) -> None:
        super().__init__()

        self.encoders = nn.ModuleDict()
        if encoders.get("camera") is not None:
            self.encoders["camera"] = nn.ModuleDict(
                {
                    "backbone": build_backbone(encoders["camera"]["backbone"]),
                    "neck": build_neck(encoders["camera"]["neck"]),
                    "vtransform": build_vtransform(encoders["camera"]["vtransform"]),
                }
            )
        if encoders.get("lidar") is not None:
            if encoders["lidar"]["voxelize"].get("max_num_points", -1) > 0:
                voxelize_module = Voxelization(**encoders["lidar"]["voxelize"])
            else:
                voxelize_module = DynamicScatter(**encoders["lidar"]["voxelize"])
            self.encoders["lidar"] = nn.ModuleDict(
                {
                    "voxelize": voxelize_module,
                    "backbone": build_backbone(encoders["lidar"]["backbone"]),
                }
            )
            self.voxelize_reduce = encoders["lidar"].get("voxelize_reduce", True)

        self.future_pred = future_pred
        self.future_world_model = None
        self.use_video_wm = (
            future_pred is not None and future_pred["mode"] == "diffusion_wm"
        )

        if self.use_video_wm:
            # Video WM absorbs fusion; do not build Diffuser / decoder / heads.
            self.fuser = None
            self.fuser_bn_act = None
            self.decoder = None
            self.heads = nn.ModuleDict()
            map_cfg = heads["map"]
            self.map_classes = list(map_cfg["classes"])
            self.map_loss = map_cfg["loss"] if "loss" in map_cfg else "focal"
            patch_size = future_pred["dit_patch_size"]
            if fuser is not None and "in_channels" in fuser:
                camera_channels = fuser["in_channels"][0]
                lidar_channels = fuser["in_channels"][1]
            else:
                camera_channels = encoders["camera"]["vtransform"]["out_channels"]
                # SparseEncoder collapses Z into channels: C * D, D=2 -> 256.
                lidar_channels = (
                    encoders["lidar"]["backbone"]["output_channels"] * 2
                )
            self.future_world_model = FutureSketchDiffuser(
                camera_channels=camera_channels,
                lidar_channels=lidar_channels,
                num_classes=len(self.map_classes),
                num_future=future_pred["num_future"],
                latent_size=future_pred["latent_size"],
                sampling_timesteps=future_pred["sampling_timesteps"],
                dit_num_layers=future_pred["dit_num_layers"],
                dit_dim=future_pred["dit_dim"],
                dit_ffn_dim=future_pred["dit_ffn_dim"],
                dit_num_heads=future_pred["dit_num_heads"],
                dit_patch_size=patch_size,
                classes=self.map_classes,
                loss=self.map_loss,
            )
            self.loss_scale = {"map": 1.0, "object": 0.1}
        else:
            if fuser is not None:
                self.fuser = build_fuser(fuser)
                self.fuser_bn_act = nn.Sequential(
                    nn.BatchNorm2d(self.fuser.out_channels),
                    nn.ReLU(),
                )
            else:
                self.fuser = None
                self.fuser_bn_act = None

            self.decoder = nn.ModuleDict(
                {
                    "backbone": build_backbone(decoder["backbone"]),
                    "neck": build_neck(decoder["neck"]),
                }
            )
            self.heads = nn.ModuleDict()
            for name in heads:
                if heads[name] is not None:
                    self.heads[name] = build_head(heads[name])

            if future_pred is not None:
                mode = future_pred["mode"]
                if mode == "latent_wm":
                    self.future_world_model = LatentWorldModel(
                        channels=self.fuser.out_channels,
                        hidden_channels=future_pred["hidden_channels"],
                        num_blocks=future_pred["num_blocks"],
                        num_future=future_pred["num_future"],
                    )
                else:
                    raise ValueError(f"unsupported future prediction mode: {mode}")

            if "loss_scale" in kwargs:
                self.loss_scale = kwargs["loss_scale"]
            else:
                self.loss_scale = dict()
                for name in heads:
                    if heads[name] is not None:
                        self.loss_scale[name] = 1.0
            self.loss_scale["noise_loss"] = 0.1
            self.loss_scale["object"] = 0.1

        self.times = {
            "extract_camera_features": [],
            "extract_lidar_features": [],
            "fuser": [],
            "decoder": [],
            "head": [],
        }

        self.init_weights()

    def init_weights(self) -> None:
        if "camera" in self.encoders:
            self.encoders["camera"]["backbone"].init_weights()

    def extract_camera_features(
        self,
        x,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W)

        if COUNT_FLOPS:
            print("FLOPS analysis: Camera backbone")
            # print(flop_count_table(FlopCountAnalysis(self.encoders["camera"]["backbone"], x)))
        x = self.encoders["camera"]["backbone"](x)
        if COUNT_FLOPS:
            print("FLOPS analysis: Camera neck")
            # print(flop_count_table(FlopCountAnalysis(self.encoders["camera"]["neck"], x)))

        x = self.encoders["camera"]["neck"](x)

        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        x = self.encoders["camera"]["vtransform"](
            x,
            points,
            camera2ego,
            lidar2ego,
            lidar2camera,
            lidar2image,
            camera_intrinsics,
            camera2lidar,
            img_aug_matrix,
            lidar_aug_matrix,
            img_metas,
        )
        return x

    def extract_lidar_features(self, x) -> torch.Tensor:
        feats, coords, sizes = self.voxelize(x)
        batch_size = coords[-1, 0] + 1
        #tic = time.time()
        x = self.encoders["lidar"]["backbone"](feats, coords, batch_size, sizes=sizes)
        if COUNT_FLOPS:
            print("FLOPS analysis: Lidar backbone")
            # print(flop_count_table(FlopCountAnalysis(self.encoders["lidar"]["backbone"], (feats, coords, batch_size, sizes))))
        # self.times['extract_lidar_features'].append(time.time() - tic)
        return x

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        feats, coords, sizes = [], [], []
        for k, res in enumerate(points):
            ret = self.encoders["lidar"]["voxelize"](res)
            if len(ret) == 3:
                # hard voxelize
                f, c, n = ret
            else:
                assert len(ret) == 2
                f, c = ret
                n = None
            feats.append(f)
            coords.append(F.pad(c, (1, 0), mode="constant", value=k))
            if n is not None:
                sizes.append(n)

        feats = torch.cat(feats, dim=0)
        coords = torch.cat(coords, dim=0)
        if len(sizes) > 0:
            sizes = torch.cat(sizes, dim=0)
            if self.voxelize_reduce:
                feats = feats.sum(dim=1, keepdim=False) / sizes.type_as(feats).view(
                    -1, 1
                )
                feats = feats.contiguous()

        return feats, coords, sizes

    @auto_fp16(apply_to=("img", "points"))
    def forward(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        gt_masks_bev=None,
        gt_masks_bev_future=None,
        future_valid=None,
        gt_ego_futures=None,
        gt_ego_trajectory=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        if isinstance(img, list):
            raise NotImplementedError
        else:
            outputs = self.forward_single(
                img,
                points,
                camera2ego,
                lidar2ego,
                lidar2camera,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                metas,
                gt_masks_bev,
                gt_masks_bev_future,
                future_valid,
                gt_ego_futures,
                gt_ego_trajectory,
                gt_bboxes_3d,
                gt_labels_3d,
                **kwargs,
            )
            return outputs

    @auto_fp16(apply_to=("img", "points"))
    def forward_single(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        gt_masks_bev=None,
        gt_masks_bev_future=None,
        future_valid=None,
        gt_ego_futures=None,
        gt_ego_trajectory=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        features = []
        for sensor in (
            self.encoders if self.training else list(self.encoders.keys())[::-1]
        ):
            if sensor == "camera":
                #tic = time.time()
                feature = self.extract_camera_features(
                    img,
                    points,
                    camera2ego,
                    lidar2ego,
                    lidar2camera,
                    lidar2image,
                    camera_intrinsics,
                    camera2lidar,
                    img_aug_matrix,
                    lidar_aug_matrix,
                    metas,
                )
                # self.times['extract_camera_features'].append(time.time() - tic)
            elif sensor == "lidar":
                feature = self.extract_lidar_features(points)
            else:
                raise ValueError(f"unsupported sensor: {sensor}")
            features.append(feature)

        if not self.training:
            # avoid OOM
            features = features[::-1]
        noise_loss = torch.tensor(0.0, device=features[0].device)
        intermediate_feats = []
        ego_trajectory = (
            gt_ego_trajectory if gt_ego_trajectory is not None else gt_ego_futures
        )

        if self.use_video_wm:
            assert len(features) == 2, features
            # encoders order: camera then lidar (restored above for eval)
            camera_feature, lidar_feature = features[0], features[1]
            batch_size = camera_feature.shape[0]
            video_logits, future_diffusion_loss = self.future_world_model(
                camera_feature,
                lidar_feature,
                ego_trajectory,
                gt_masks_bev,
                gt_masks_bev_future,
                future_valid,
            )
            current_logits = video_logits[:, 0]
            future_logits = video_logits[:, 1:]
            if self.training:
                outputs = {}
                map_losses = self.future_world_model.loss_from_logits(
                    current_logits, gt_masks_bev
                )
                for name, val in map_losses.items():
                    outputs[f"loss/map/{name}"] = val * self.loss_scale["map"]
                valid = future_valid.reshape(-1) > 0
                if valid.any():
                    future_losses = self.future_world_model.loss_from_logits(
                        future_logits.flatten(0, 1)[valid],
                        gt_masks_bev_future.flatten(0, 1)[valid],
                    )
                    for name, value in future_losses.items():
                        outputs[f"loss/future/{name}"] = (
                            value * self.future_pred["loss_weight"]
                        )
                outputs["loss/future/diffusion"] = (
                    future_diffusion_loss
                    * self.future_pred["diffusion_loss_weight"]
                )
                return outputs

            outputs = [{} for _ in range(batch_size)]
            current_prob = torch.sigmoid(current_logits)
            future_prob = torch.sigmoid(future_logits)
            for k in range(batch_size):
                outputs[k].update(
                    {
                        "masks_bev": current_prob[k].cpu(),
                        "gt_masks_bev": gt_masks_bev[k].cpu(),
                        "masks_bev_future": future_prob[k].cpu(),
                        "gt_masks_bev_future": gt_masks_bev_future[k].cpu(),
                        "future_valid": future_valid[k].cpu(),
                        "masks_bev_intermediate": None,
                    }
                )
            return outputs

        if self.fuser is not None:
            if "Diffuser" in self.fuser.__class__.__name__:
                if COUNT_FLOPS:
                    print("FLops analysis: Diffuser")
                    x = self.fuser(features)
                    x = self.fuser_bn_act(x)

                else:
                    x, noise_loss, intermediate_feats = self.fuser(features)
                    x = self.fuser_bn_act(x)
            else:
                x = self.fuser(features)
        else:
            assert len(features) == 1, features
            x = features[0]
        fused_x = x
        batch_size = x.shape[0]
        if COUNT_FLOPS:
            print("FLOPS analysis: decoder backbone")
            # print(flop_count_table(FlopCountAnalysis(self.decoder["backbone"], x.clone())))
        x = self.decoder["backbone"](x)
        x = self.decoder["neck"](x)
        future_logits = None
        future_diffusion_loss = None
        if self.future_world_model is not None:
            if self.future_pred["mode"] == "latent_wm":
                future_features = self.future_world_model(fused_x, gt_ego_futures)
                decoded_future = []
                for future_feature in future_features:
                    decoded = self.decoder["backbone"](future_feature)
                    decoded = self.decoder["neck"](decoded)
                    decoded_future.append(
                        self.heads["map"].predict_logits(decoded)
                    )
                future_logits = torch.stack(decoded_future, dim=1)
            else:
                raise ValueError(
                    f"unsupported future prediction mode: {self.future_pred['mode']}"
                )
        # self.times['decoder'].append(time.time() - tic)
        if len(intermediate_feats) > 0:
            for i, feat in enumerate(intermediate_feats):
                feat = self.decoder["backbone"](feat)
                feat = self.decoder["neck"](feat)
                intermediate_feats[i] = feat

        if self.training:
            outputs = {}
            for type, head in self.heads.items():
                if type == "object":
                    pred_dict = head(x, metas)
                    losses = head.loss(gt_bboxes_3d, gt_labels_3d, pred_dict)
                elif type == "map":
                    losses = head(x, gt_masks_bev)
                else:
                    raise ValueError(f"unsupported head: {type}")
                for name, val in losses.items():
                    # Train: requires_grad 区分 loss vs stats。
                    # Val（DistValLossHook 的 no_grad）：requires_grad 恒为 False，
                    # 仍把真实 loss 记入 loss/，否则 val/loss 会只剩 noise。
                    if val.requires_grad:
                        as_loss = True
                    elif not torch.is_grad_enabled():
                        as_loss = type == "map" or "loss" in name
                    else:
                        as_loss = False
                    if as_loss:
                        outputs[f"loss/{type}/{name}"] = val * self.loss_scale[type]
                    else:
                        outputs[f"stats/{type}/{name}"] = val
            losses["noise_loss"] = noise_loss
            outputs[f"loss/noise_loss"] = losses['noise_loss'] * self.loss_scale["noise_loss"]
            if future_logits is not None:
                valid = future_valid.reshape(-1) > 0
                flat_logits = future_logits.flatten(0, 1)
                flat_targets = gt_masks_bev_future.flatten(0, 1)
                if valid.any():
                    future_losses = self.heads["map"].loss_from_logits(
                        flat_logits[valid], flat_targets[valid]
                    )
                    for name, value in future_losses.items():
                        outputs[f"loss/future/{name}"] = (
                            value * self.future_pred["loss_weight"]
                        )
                if future_diffusion_loss is not None:
                    outputs["loss/future/diffusion"] = (
                        future_diffusion_loss
                        * self.future_pred["diffusion_loss_weight"]
                    )
            return outputs
        else:
            outputs = [{} for _ in range(batch_size)]
            for type, head in self.heads.items():
                if type == "object":
                    #tic = time.time()
                    pred_dict = head(x, metas)
                    # self.times['head'].append(time.time() - tic)
                    bboxes = head.get_bboxes(pred_dict, metas)
                    bboxes_intermediates = []

                    for k, (boxes, scores, labels) in enumerate(bboxes):
                        outputs[k].update(
                            {
                                "boxes_3d": boxes.to("cpu"),
                                "scores_3d": scores.cpu(),
                                "labels_3d": labels.cpu(),
                                "boxes_3d_intermediate": [],
                                "scores_3d_intermediate": [],
                                "labels_3d_intermediate": [],
                            }
                        )
                    if len(intermediate_feats)>0:
                        for feat in intermediate_feats:
                            pred_dict_intermediate = head(feat, metas)
                            bboxes_intermediate = head.get_bboxes(pred_dict_intermediate, metas)
                            bboxes_intermediates.append(bboxes_intermediate)

                        for bboxes_intermediate in bboxes_intermediates:
                            for k, (boxes, scores, labels,) in enumerate(bboxes_intermediate):
                                outputs[k]["boxes_3d_intermediate"].append(boxes.to("cpu"))
                                outputs[k]["scores_3d_intermediate"].append(scores.cpu())
                                outputs[k]["labels_3d_intermediate"].append(labels.cpu()
                                )

                elif type == "map":
                    #tic = time.time()
                    logits = head(x)
                    if COUNT_FLOPS:
                        print("FLOPS analysis: map head")
                        # print(flop_count_table(FlopCountAnalysis(head, x)))
                    #self.times['head'].append(time.time() - tic)
                    logits_intermediate = []
                    if len(intermediate_feats) > 0:
                        for feat in intermediate_feats:
                            logits_intermediate.append(head(feat))
                    for k in range(batch_size):
                        outputs[k].update(
                            {
                                "masks_bev": logits[k].cpu(),
                                "gt_masks_bev": gt_masks_bev[k].cpu(),
                                "masks_bev_future": (
                                    torch.sigmoid(future_logits[k]).cpu()
                                    if future_logits is not None
                                    else None
                                ),
                                "gt_masks_bev_future": (
                                    gt_masks_bev_future[k].cpu()
                                    if gt_masks_bev_future is not None
                                    else None
                                ),
                                "future_valid": (
                                    future_valid[k].cpu()
                                    if future_valid is not None
                                    else None
                                ),
                                "masks_bev_intermediate": [logit[k].cpu() for logit in logits_intermediate] if len(logits_intermediate) > 0 else None,
                            }
                        )
                else:
                    raise ValueError(f"unsupported head: {type}")

            # for k, v in self.times.items():
            #     print(f"{k}: {torch.mean(torch.tensor(v))}")
            return outputs

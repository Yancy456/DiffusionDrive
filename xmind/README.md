# X-Mind BEV Sketch + Recurrent Block Diffusion（分层 DDIM）

最小复现：条件生成未来 BEV sketch（不含轨迹 planner / VLA）。

扩散后端为 **DDPM 噪声日程 + DDIM 层间更新**（默认 `ddim_eta=0`），不是论文原文的 Flow Matching。

## 环境

```bash
conda activate diffusionD
export OPENSCENE_DATA_ROOT=/data_minio/data0/openscene_navsim
export NUPLAN_MAPS_ROOT=/data_minio/data0/openscene_navsim/maps
export PYTHONPATH=/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind:$PYTHONPATH
```

## 数据

| 路径 | 用途 |
|------|------|
| `$OPENSCENE_DATA_ROOT/navsim_logs/{trainval,test}` | 标注 / ego / 相机元数据 |
| `$OPENSCENE_DATA_ROOT/sensor_blobs/{trainval,test}` | 相机图像（trainval 不完整，Dataset 自动过滤缺 L0/F0/R0 样本） |
| `$NUPLAN_MAPS_ROOT` | HD map，用于在线栅格化 sketch GT |

**GT 仅来自地图矢量 + 帧级标注**，不使用其他模型伪标签。

## 模型要点

- Sketch：`C×T×H×W = 4×8×128×256`（road / centerline / vehicle / pedestrian）
- DC-AE：压到约 96 latent tokens（`4×8×12`）
- RBD：K=5 Transformer blocks；训练 teacher-forcing 在 `{800,600,400,200,0}` 上学 ε；推理一次 forward 内做 K 次 DDIM step

## 训练

```bash
# 1) DC-AE 重建
bash scripts/train_dcae.sh

# 2) RBD + DDIM（需先有 DC-AE ckpt）
bash scripts/train_rbd.sh

# 3) 可视化
bash scripts/infer.sh
```

调试可用 `MAX_SCENES=32 bash scripts/train_dcae.sh`。配置见 `configs/default.yaml`。

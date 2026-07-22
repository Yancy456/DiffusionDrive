# X-Mind BEV Sketch + 标准 DDIM（前视 CAM_F0）

最小复现：用前视 RGB 条件生成未来 BEV sketch（不含轨迹 planner / VLA）。

扩散为 **标准 ε-预测 + 多步 DDIM**（默认 `num_inference_steps=50`，`ddim_eta=0`）。无 RBD、无 LiDAR、无自车 status。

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
| `$OPENSCENE_DATA_ROOT/sensor_blobs/{trainval,test}` | 前视 CAM_F0 图像（缺 F0 样本会被过滤） |
| `$NUPLAN_MAPS_ROOT` | HD map，用于在线栅格化 sketch GT |

**条件输入**：仅 `CAM_F0` RGB（裁剪后 resize 到 `3×256×512`）。

**GT**：地图矢量 + 帧级标注栅格化后，再乘前视 FOV mask（`fov_scale=1.6`，与 `visualization/export_hdmap_fov_f0.py` 一致）；外视野置 0。

## 模型要点

- Sketch：`C×T×H×W = 5×8×128×256`（lane / crosswalk / vehicle / pedestrian / bicycle）
- DC-AE：压到约 96 latent tokens（`4×8×12`）
- DenoiseTransformer：`num_blocks` 层堆叠；训练随机 `t` 预测 ε；推理多步 DDIM

## 训练

```bash
# 1) DC-AE 重建（FOV-masked GT）
bash scripts/train_dcae.sh

# 2) 标准 DDIM（需先有 DC-AE ckpt）
bash scripts/train_ddim.sh

# 3) 可视化
bash scripts/infer.sh
```

调试可用 `MAX_SCENES=16 bash scripts/train_dcae.sh`。配置见 `configs/default.yaml`。

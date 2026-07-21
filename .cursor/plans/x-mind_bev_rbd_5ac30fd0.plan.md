---
name: X-Mind BEV RBD
overview: 在 `/data_minio/data0/diffusionDrive/xmind` 新建独立复现工程：仅做未来 BEV sketch 预测，用 Recurrent Block Diffusion + DDPM；数据固定使用 `/data_minio/data0/openscene_navsim`（trainval/test + maps），sketch GT 仅由数据集地图与标注在线栅格化。
todos:
  - id: scaffold
    content: 创建 xmind/ 包结构、default.yaml、README（openscene_navsim 路径与环境）
    status: completed
  - id: sketch-data
    content: 实现 SketchRasterizer + NavsimSketchDataset（过滤缺传感器样本；多帧 sketch GT）
    status: completed
  - id: dcae
    content: 实现 DC-AE 与 train_dcae.py/脚本，trainval 子集可重建
    status: completed
  - id: rbd-model
    content: 实现 RBD Transformer（K=5 层间 DDPM）+ XMindBEV 组装
    status: completed
  - id: train-infer
    content: 实现 train_rbd.py、infer_viz.py 与 shell 脚本，跑通训练与可视化验收
    status: completed
isProject: false
---

# X-Mind BEV Sketch + RBD（DDPM）最小复现

## 范围（本阶段锁定）

- **只做**：条件生成未来 BEV sketch（Visual CoT 的世界模型部分）
- **不做**：轨迹 planner、完整 VLA/LLM、导航/限速面板（X-Mind 原论文里的部分 prior）
- **数据**：固定使用 [`/data_minio/data0/openscene_navsim`](/data_minio/data0/openscene_navsim)（NAVSIM OpenScene **trainval / test**，非 SGDrive mini）
- **骨干**：无官方 LLM 权重，用**轻量 Transformer** 模拟 RBD「深度=去噪步」
- **扩散**：使用 **DDPM**（`diffusers.DDPMScheduler`），**不用** Flow Matching；RBD 把离散去噪步摊到 K 个 Transformer block

## 数据路径（已锁定）

```bash
export OPENSCENE_DATA_ROOT=/data_minio/data0/openscene_navsim
export NUPLAN_MAPS_ROOT=/data_minio/data0/openscene_navsim/maps
```

| 子路径 | 内容 | 检查结论 |
|--------|------|----------|
| `navsim_logs/trainval` | 1310 pkl | 可读；含 `anns` / `cams` / `map_location` / `driving_command` 等 |
| `navsim_logs/test` | 147 pkl | 可读 |
| `sensor_blobs/trainval` | 1008 个 log 目录 | **不完整**：约 302 个 pkl 无对应传感器目录；已有目录内相机帧也远少于 pkl 帧数，直接 `SceneLoader` 全量加载易 `FileNotFoundError` |
| `sensor_blobs/test` | 147 目录 | 相对更完整，可作评测优先 |
| `maps/` | 4 城 + `nuplan-maps-v1.0.json` | `get_maps_api` 可查 lane 等，**可用于标注栅格化 GT** |

**训练可用性结论**：地图 + 标注 **可用**（sketch GT / DC-AE 可先跑）；带相机条件的 RBD **必须过滤**「当前帧 L0/F0/R0 文件存在」的样本（必要时只要求当前帧有图，history 用 `SensorConfig` 按需加载）。实现里在 Dataset 中跳过缺图 token，禁止假设全量 trainval 传感器齐全。

## 数据与 Sketch GT

**GT 约束：仅使用数据集中的地图矢量与帧级标注（`map_api` + `anns.gt_boxes`/`gt_names`）在线栅格化；禁止用其他模型（MapTR、分割网络、teacher 等）的伪标签或生成结果作为监督。**

复用 NAVSIM 加载与栅格化逻辑（参考 [`transfuser_features.py`](navsim/agents/diffusiondrive/transfuser_features.py) / [`dataclasses.py`](navsim/common/dataclasses.py)）：

| 项 | 设定 |
|----|------|
| 条件输入 | 当前帧相机 L0\|F0\|R0（与 Transfuser 一致）+ ego status（cmd/vel/acc）；缺图样本丢弃 |
| Sketch 尺寸 | `C×T×H×W`，默认 `C=4, T=8, H=128, W=256`（0.25 m/px，前向约 32 m） |
| 通道 | road / centerline / vehicle / pedestrian（由现有 `bev_semantic_classes` 拆成 multi-hot） |
| 时间 | 当前帧起未来 8 帧 @ 0.5 s；每帧用该帧 ego+anns+map 栅格化后变换到**当前帧 ego 坐标**（未来帧 **不依赖** 相机，只依赖 log 标注） |
| 特权 prior | 本阶段不画 route/红灯条 |

## 模型结构

```mermaid
flowchart TB
  Cam["Camera L0_F0_R0"] --> ImgEnc["Image Encoder ResNet34"]
  Status["Ego Status"] --> StatMLP["Status MLP"]
  ImgEnc --> Tokens["Context Tokens"]
  StatMLP --> Tokens

  Noise["x_T ~ N0I"] --> RBD
  Tokens --> RBD

  subgraph RBD ["Recurrent Block Diffusion K=5 DDPM"]
    B1["Transformer Block1 + eps head"]
    B2["Block2 + eps head shared"]
    B3["Block3"]
    B4["Block4"]
    B5["Block5"]
    B1 -->|"scheduler.step eps"| B2 --> B3 --> B4 --> B5
  end

  B5 --> Zclean["Denoised latent x0"]
  Zclean --> DCAEDec["Frozen or jointly DC-AE Decoder"]
  DCAEDec --> Sketch["Pred sketch C x T x H x W"]
```

### DC-AE（域内自编）

- 输入：sketch `(B, C*T, H, W)` 或 `(B, C, T, H, W)`
- 输出 latent：压到约 **96 tokens** 量级
- 先可单独预训练 AE（重建 MSE），再冻结 encoder、训 RBD

### RBD + DDPM

- `DDPMScheduler`，`prediction_type="epsilon"`，`num_train_timesteps=1000`；K=5 离散步（如 `{800,600,400,200,0}`）
- 训练：`L_eps = mean_k ||ε_θ^{(k)} - ε||^2` + 可选 `L_img`
- 推理：一次 forward 内逐 block `scheduler.step`，再 DC-AE decode

## 目录布局

```text
xmind/
  README.md
  configs/default.yaml          # 写入上述 OPENSCENE / NUPLAN 路径
  xmind/
    data/
      navsim_sketch_dataset.py  # 过滤缺传感器
      sketch_rasterizer.py
    models/
      dcae.py / image_encoder.py / rbd_transformer.py / xmind_bev.py
    losses.py
    train_dcae.py / train_rbd.py / infer_viz.py
  scripts/
    train_dcae.sh / train_rbd.sh / infer.sh   # 开头 export 两路径
```

依赖：`diffusionD` conda + `diffusers` + 本仓库 `navsim` 作数据 API。

## 训练流程

1. **DC-AE**：仅 sketch（可不读相机），`trainval` 过滤后子集
2. **RBD**：需当前帧 L0/F0/R0 存在；`L_WM = λ_eps L_eps + λ_img L_img`
3. **可视化**：`infer_viz.py`；优先用 sensor 更完整的 `test` 或已过滤 token

## 验收标准

- 用 `OPENSCENE_DATA_ROOT` / `NUPLAN_MAPS_ROOT` 能产出 `(4,8,128,256)` 标注栅格 GT
- Dataset 自动跳过缺图样本，训练不因 `FileNotFoundError` 中断
- DC-AE / RBD 在过滤后的 trainval 上 loss 下降，可视化可辨

## 与论文的差距（有意简化）

- DDPM 非原文 Flow Matching；无大 LLM / 无轨迹头
- 传感器不完整 → 有效样本量小于 1310 logs，需过滤
- T=8、通道更少；非内部大规模数据

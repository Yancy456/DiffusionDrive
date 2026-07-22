---
name: DDIM Front FOV
overview: 去掉 RBD，改为标准 ε-预测 + 多步 DDIM；条件仅为前视 CAM_F0 RGB（无 LiDAR、无自车 status）；sketch GT 用前视 FOV mask（与 visualization 一致）。
todos:
  - id: ddim-model
    content: RBDTransformer → 标准 DenoiseTransformer（随机 t + 多步 DDIM）；去掉 StatusEncoder；更新 XMindBEV / config / train&infer
    status: completed
  - id: front-fov-data
    content: Dataset 仅加载 CAM_F0（不加载 LiDAR、不产出 status）；前视 FOV-masked sketch GT
    status: completed
  - id: front-encode
    content: ImageEncoder 保持 3 通道 RGB；context 仅 F0 图像 token；collate / infer 同步
    status: completed
  - id: docs-smoke
    content: 更新 README；MAX_SCENES 冒烟验证 DC-AE→DDIM→infer
    status: in_progress
isProject: false
---

# 前摄 RGB + FOV mask + 标准 DDIM（无雷达）

## 目标锁定

1. **不用 RBD**：标准扩散——训练随机 `t` 预测 ε；推理 `DDIMScheduler` 多步（默认 50，`eta=0`）。骨干仍是现有轻量 Transformer（**非**官方 DiT / adaLN-Zero）。
2. **前视条件**：只用 `CAM_F0` RGB（与 `[export_hdmap_fov_f0.py](xmind/visualization/export_hdmap_fov_f0.py)` 一致）；**不加载、不输入 LiDAR**。
3. **不输入自车信息**：去掉 `driving_command / velocity / acceleration` 及 `StatusEncoder`；context **仅** F0 图像 token。
4. **Sketch GT**：仍 4 通道、`128×256`；前视 FOV mask（`fov_scale=1.6`）置外视野为 0。

```mermaid
flowchart LR
  F0[CAM_F0_RGB] --> ImgEnc[ImageEncoder]
  ImgEnc --> Ctx[context_tokens]
  SketchGT[FOV_masked_sketch] --> DCAE[DC_AE]
  DCAE --> Z0[z0]
  Ctx --> Net[DenoiseTransformer]
  Z0 --> Net
  Net -->|"train random t"| Loss[loss_eps_plus_img]
  Net -->|"infer N-step DDIM"| Zhat[z_hat]
  Zhat --> Dec[DC_AE_decode]
```



## 骨干说明（不是官方 DiT）

复用现有 block（self-attn + cross-attn(条件) + FFN + 简单 time scale/shift）。`num_blocks` = 网络深度；采样器用 DDIM。不做官方 DiT 的 patchify / adaLN-Zero。

### DenoiseTransformer 结构图

输入：`x_t`（带噪 latent）、`t`（时间步）、`context`（仅 F0 图像 token）。与 RBD 的区别：全部 `DenoiseBlock` 在**同一次** forward、**同一个** `t` 下串行堆叠；不是每 block 一步去噪。

```mermaid
flowchart TB
  subgraph inputs [Inputs]
    Xt["x_t B x 4 x 8 x 12"]
    T["t B"]
    Ctx["context B x N_img x 256"]
  end

  Xt --> Flatten["flatten to tokens B x 96 x 4"]
  Flatten --> InProj["Linear 4 to 256"]
  InProj --> AddPos["plus pos_emb"]
  T --> TimeEmb["TimestepEmbedding"]
  TimeEmb --> TEmb["t_emb B x 256"]

  AddPos --> B1
  TEmb --> B1
  Ctx --> B1

  subgraph blocks [DenoiseBlock x num_blocks]
    B1["Block1: time_scale_shift then SelfAttn then CrossAttn_ctx then FFN"]
    B2["Block2 ..."]
    BK["BlockK ..."]
    B1 --> B2 --> BK
  end

  TEmb --> B2
  Ctx --> B2
  TEmb --> BK
  Ctx --> BK

  BK --> EpsHead["LayerNorm plus MLP"]
  EpsHead --> EpsTok["eps tokens B x 96 x 4"]
  EpsTok --> Reshape["reshape"]
  Reshape --> EpsHat["eps_hat B x 4 x 8 x 12"]
```



单个 `DenoiseBlock` 内部：

```mermaid
flowchart LR
  X["x tokens"] --> TS["x times 1+scale plus shift from t_emb"]
  TS --> SA["SelfAttn + residual"]
  SA --> CA["CrossAttn with context + residual"]
  CA --> FFN["FFN + residual"]
  FFN --> Out["x out"]
```



## 1. 扩散模型：RBD → 标准 DDIM Transformer

- `[rbd_transformer.py](xmind/xmind/models/rbd_transformer.py)` → `ddim_transformer.py`：`DenoiseBlock` + `DenoiseTransformer`
  - 一次 `forward(x_t, t, context)` 过全部 block
  - 训练：`t ~ U(0,T-1)`，ε-MSE，并由 ε 得 `x0_hat` 供 `loss_img`
  - 推理：`set_timesteps(num_inference_steps)` + `scheduler.step`
- `[xmind_bev.py](xmind/xmind/models/xmind_bev.py)`：`self.denoise`；**删除 `StatusEncoder` / `status` 入参**；`encode_context` 只吃 F0 图像
- 配置 `rbd:` → `ddim:`（去掉 `status_dim`；`num_inference_steps: 50`，`save_dir: .../exp/ddim`）
- `train_rbd.py` / `train_rbd.sh` → `train_ddim.py` / `train_ddim.sh`；infer 指向新 ckpt

## 2. 数据：仅 CAM_F0 + 前视 FOV mask（无 LiDAR / status）

改 `[navsim_sketch_dataset.py](xmind/xmind/data/navsim_sketch_dataset.py)`：

- `SensorConfig`：`cam_f0=[current_idx]`；其余相机与 `**lidar_pc=False**`
- 过滤：当前帧 **F0 图像**必须存在（不再要求 L0/R0）
- **不再组装 / 返回 `status`**；collate 同步去掉该字段
- 相机：`f0 = cam_f0.image[28:-28]`，resize 到 `(512, 256)` → `camera` `(3, 256, 512)`
- Sketch：乘 F0 FOV mask（逻辑对齐 visualization 的 `build_f0_fov_mask`，并适配 `SketchRasterizer` 像素约定）；T 帧共用当前帧 mask

新增 `[xmind/xmind/data/fov_mask.py](xmind/xmind/data/fov_mask.py)`：`build_f0_fov_mask_for_sketch(...)`

`configs/default.yaml`：`fov_scale: 1.6`；无 LiDAR / 深度相关配置。

## 3. 编码：仅 F0 RGB → context

- `[ImageEncoder](xmind/xmind/models/image_encoder.py)`：保持 **3 通道**预训练 ResNet
- `encode_context` / collate / `infer_viz`：只传 `camera`；**不传 status / lidar**
- 删除 `StatusEncoder` 引用（可保留类定义但不再接入）

## 4. DC-AE / 文档 / 验收

- GT 带 FOV mask → **重训 DC-AE** 再训 DDIM
- README：条件 = **仅** F0 RGB（无 LiDAR、无自车 status）；标准 DDIM；无 RBD
- 冒烟：`MAX_SCENES=16`；抽查 sketch 外视野为黑、仅 F0 输入

## 非目标

- 官方 DiT / adaLN-Zero
- LiDAR / 深度图条件
- 侧后摄 / 全景拼接
- 自车 status / 导航指令作为条件
- 可视化那套 lane/crosswalk/bicycle 大画布图层


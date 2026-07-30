---
name: DifFUSER未来帧预测改造
overview: 在 DifFUSER 现有「当前帧 BEV sketch 生成」流水线上，以严格控制变量的方式新增未来帧（t+0.5/1.0/1.5s）BEV sketch 预测能力，同时实现并对比两种世界模型方案：A) LAW 式 latent world model 回归模块；C) X-Mind 式 diffusion 生成未来 sketch。
todos:
  - id: data-future-index
    content: Dataset：sample.json 构建 next 链 + token->info 全量映射，get_data_info 输出 future_infos
    status: completed
  - id: data-future-raster
    content: 新增 LoadFutureBEVSegmentation：未来帧 sketch 栅格化、增广一致性、gt_ego_futures，兼容 RandomFlip3D
    status: completed
  - id: verify-labels
    content: 可视化校验未来帧 GT sketch 与轨迹条件的正确性
    status: completed
  - id: model-latent-wm
    content: 方案A：卷积 latent world model（action 条件、自回归3步、共享 decoder+head）接入 BEVFusion
    status: completed
  - id: model-diffusion-wm
    content: 方案C：未来 sketch 扩散分支（复用 Diffuser 调度 + BevWanDiT，条件=融合特征+轨迹）接入 BEVFusion
    status: completed
  - id: configs-scripts
    content: 新增两套模型/运行配置与启动脚本，超参对齐 baseline
    status: completed
  - id: eval-viz
    content: 扩展评测（future 分步 IoU）与 viz panel（未来帧 GT vs 预测）
    status: completed
  - id: smoke-regression
    content: 冒烟测试 A/C 跑通训练+验证；future_pred=null 回归校验与 baseline 一致
    status: completed
isProject: false
---

# DifFUSER 未来帧 BEV sketch 预测改造计划

## 设计原则（控制变量）

- 当前帧路径（encoders → Diffuser 融合 → decoder → `BEVSegmentationHead`）**一行不改**；所有新能力通过 `future_pred` 配置开关注入，`future_pred: null` 时模型与数据流和现 baseline 完全一致。
- 方案 A 与方案 C 共享**同一套数据侧未来帧标签与轨迹条件**、同一套训练超参（lr/batch/epochs 与 [DifFUSER/configs/run/train_bev_agents.yaml](DifFUSER/configs/run/train_bev_agents.yaml) 相同），只在未来分支模块上不同，保证三组实验（baseline / A / C）可比。
- 默认标签定义（沿用 LAW/X-Mind 结论，做成可切换开关 `future_coord: ego`）：未来帧 sketch 在**未来帧自车（lidar）坐标系**栅格化（ego 居中、地图滚动），模型以 **GT ego 未来相对位姿 (x, y, yaw)×3** 作为 action 条件（teacher forcing，DifFUSER 无 planner）。预测帧数 `num_future: 3`（nuScenes keyframe 0.5s 间隔，共 1.5s）。

## 数据侧改造（A/C 共用）

### 1. Dataset 提供未来帧索引与信息
[DifFUSER/mmdet3d/datasets/nuscenes_dataset.py](DifFUSER/mmdet3d/datasets/nuscenes_dataset.py)：
- info pkl 无 `scene_token`/`next`，在 `NuScenesDataset.__init__` 中直接读取 `{dataset_root}/{version}/sample.json`（轻量 JSON，无需 devkit 初始化），构建 `token -> next_token` 映射；同时在 `load_annotations` 里保留 **load_interval 抽样前** 的 `token -> info` 全量字典，保证抽帧后仍能取到未来帧 info。
- `get_data_info` 新增：当 `future_frames > 0` 时沿 next 链取 k=1..3 帧的 info，输出 `future_infos`（含 `ego2global`、`lidar2ego`、`gt_boxes`、`gt_names`、`valid_flag`），scene 末尾缺帧则该步标记 invalid。

### 2. 未来帧 sketch 栅格化 pipeline
[DifFUSER/mmdet3d/datasets/pipelines/loading.py](DifFUSER/mmdet3d/datasets/pipelines/loading.py)：
- 新增 `LoadFutureBEVSegmentation`（复用 `LoadBEVSegmentation` 的地图/多边形栅格化方法），对每个未来帧：
  - 地图通道：用未来帧 `lidar2global` 计算 patch_box/patch_angle 调 `get_map_mask`（同现有 L370-413 逻辑）。
  - agents 通道：用未来帧 info 中的 `gt_boxes`（未来 lidar 坐标）构造角点填充 vehicle/pedestrian；ego 矩形恒居中（未来 ego 坐标系）。
  - **增广一致性**：对未来帧内容同样施加当前样本的 `lidar_aug_matrix`（与现有 `__call__` 里 `point2lidar` 的处理方式一致），使未来标签与增广后的当前帧特征处于同一全局变换下。
  - 输出 `gt_masks_bev_future` [3, 6, 200, 200]、`future_valid` [3]、`gt_ego_futures` [3, 3]（未来 ego 相对当前增广 lidar 系的 x/y/yaw）。
- 兼容 `RandomFlip3D`：确认其对 `gt_masks_bev` 的翻转处理，把 `gt_masks_bev_future` 加入同样翻转，并对 `gt_ego_futures` 做 y/yaw 取反。
- [DifFUSER/configs/nuscenes/default.yaml](DifFUSER/configs/nuscenes/default.yaml) 的 train/test pipeline 与 `Collect3D` keys 在**新配置文件**中追加（不改 baseline 配置）。

## 模型侧改造

[DifFUSER/mmdet3d/models/fusion_models/bevfusion.py](DifFUSER/mmdet3d/models/fusion_models/bevfusion.py)：`BEVFusion.__init__` 新增 `future_pred` 配置（`mode: null | latent_wm | diffusion_wm`），`forward_single` 在融合特征 `x = fuser_bn_act(...)`（L286-296 之后）分出未来分支；训练时新增 `loss/future/...`，推理时 outputs 增加 `masks_bev_future` [3, 6, 200, 200]。

### 方案 A：LAW 式 latent world model（`mode: latent_wm`）
新文件 `DifFUSER/mmdet3d/models/world_models/latent_world_model.py`：
- 输入融合 BEV 特征 [B, 336, 128, 128] + 单步相对位姿 (x, y, yaw)。BEV 128×128=16k tokens 无法做 LAW 的全量 self-attention，改用**卷积残差块 + action FiLM/通道拼接**做单步转移（LAW 的 action-aware MLP 思想的稠密 BEV 版），**自回归展开 3 步、权重共享**（LAW 附录 Table 8 做法），每步条件为该步相对上一步的位姿。
- 每步预测的未来融合特征经**共享**的 `decoder` + `BEVSegmentationHead`（bevfusion.py L311-327 同一路径）解码未来 sketch，用 `gt_masks_bev_future` 按 `future_valid` 掩码算 focal loss（与当前帧同款 `sigmoid_focal_loss`）。
- 可选辅助 latent MSE（LAW 式）不做——未来帧特征需要重跑 encoder，成本高且 sketch 监督已足够。

### 方案 C：diffusion 生成未来 sketch（`mode: diffusion_wm`）
新文件 `DifFUSER/mmdet3d/models/world_models/future_sketch_diffuser.py`：
- **不改动现有 `Diffuser`**（保持融合路径），新建一个复用 [DifFUSER/mmdet3d/models/fusers/diffuser.py](DifFUSER/mmdet3d/models/fusers/diffuser.py) 扩散调度/DDIM 采样代码、以 `BevWanDiT` 为 denoiser 的未来分支：
  - x0 目标 = 3 帧未来 sketch 堆叠 [B, 18, 100, 100]（200×200 标签 avg-pool ×2 控制成本，X-Mind 用 DC-AE 压缩的同思路简化版）。
  - condition = 融合特征 `x` 经 1×1 conv + 插值对齐到 100×100，再拼接轨迹 embedding（broadcast 成通道）。
  - 训练：`pred_x0` MSE（同 `get_noise_loss`）+ 对 x_pred 的 focal loss；推理：DDIM 4 步从噪声采样 → 上采样回 200×200 输出 `masks_bev_future`。

## 配置与脚本

- 新模型配置：`DifFUSER/configs/nuscenes/seg/diffuser_wm_latent.yaml`、`diffuser_wm_diffusion.yaml`，继承 `diffuser.yaml` 结构，仅增加 `future_pred`、dataset `future_frames: 3`、pipeline 的 `LoadFutureBEVSegmentation` 与 Collect keys、`loss_scale` 中未来分支权重。
- 新运行配置：`DifFUSER/configs/run/train_bev_agents_wm_latent.yaml`、`train_bev_agents_wm_diffusion.yaml`，除 `model_config` 与 `run_dir` 外与 [train_bev_agents.yaml](DifFUSER/configs/run/train_bev_agents.yaml) 完全一致（lr 1e-4、bs 8、10 epochs、max_train_samples 100000），对应启动脚本 `scripts/run_train_bev_agents_wm_*.sh`（沿用 conda diffusionD 环境，参数全在 YAML）。

## 评测与可视化

- [DifFUSER/mmdet3d/datasets/nuscenes_dataset.py](DifFUSER/mmdet3d/datasets/nuscenes_dataset.py) 的 map 评测扩展：当输出含 `masks_bev_future` 时，按未来步分别报每类 IoU（`future@0.5s/1.0s/1.5s`），当前帧指标口径不变，直接与 baseline 对比。
- 扩展现有 eval/viz 脚本（`train_eval/run_eval_bev_agents.py`、viz_compare 流程）：panel 增加未来 3 帧 GT sketch vs 预测 sketch 对比列。

## 验证步骤

1. 冒烟测试：小样本单卡跑通 A、C 两配置的 train + val 各一个 iter，确认 shape/loss 正常。
2. 标签正确性：先单独可视化若干样本的 `gt_masks_bev_future`（3 帧滚动 sketch + ego 居中 + 轨迹箭头），人工确认栅格化和增广一致性无误后再启动训练。
3. 回归验证：`future_pred: null` 下与现 baseline 配置产生完全相同的数据 batch 与 loss 项（控制变量校验）。

```mermaid
flowchart LR
    subgraph current [当前帧路径（不改动）]
        sensors[相机+LiDAR] --> enc[Encoders] --> fuser[Diffuser融合] --> feat["融合BEV特征 336x128x128"] --> dec[Decoder] --> head[SegHead] --> cur[当前帧sketch]
    end
    subgraph futureData [新增数据侧]
        nextTok[sample.json next链] --> futGT["gt_masks_bev_future 3x6x200x200"]
        nextTok --> traj["GT ego轨迹 3x(x,y,yaw)"]
    end
    feat --> wmA["方案A: 卷积WorldModel 自回归x3"] --> dec
    dec --> futA[未来sketch A]
    feat --> wmC["方案C: 未来sketch扩散 (BevWanDiT)"] --> futC[未来sketch C]
    futGT -. focal监督 .-> futA
    futGT -. "pred_x0 MSE+focal" .-> futC
    traj --> wmA
    traj --> wmC
```
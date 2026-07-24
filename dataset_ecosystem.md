# 自动驾驶数据集关系：nuScenes、nuPlan、OpenScene、nuReasoning

Motional（原 nuTonomy）与 OpenDriveLab 等社区在 **同一研究脉络** 上发布了多套数据：有的侧重 **感知**，有的侧重 **规划/端到端**，有的侧重 **推理**。它们 **不是同一份数据的重复命名**，但存在 **派生、裁剪、评测绑定** 关系。

---

## 一句话定位

| 数据集 | 发布方 | 核心任务 | 与谁的关系 |
|--------|--------|----------|------------|
| **nuScenes** | Motional | 3D 检测 / 跟踪 / 地图等 **感知** | 生态 **基座之一**；Boston + Singapore，约 1000×20s |
| **nuPlan** | Motional | **运动规划**、行为预测、闭环仿真 | 生态 **基座之二**；多城 **~1200+ 小时** 级 log，带 nuPlan HD map |
| **OpenScene** | OpenDriveLab | 占用 / 流场、E2E 预训练、**NAVSIM** 用数据 | **源自 nuPlan**（2 Hz 精简 + 额外 occupancy/flow 等），体积远小于完整 nuPlan |
| **nuReasoning** | Motional + UCLA | **长尾场景推理** + 规划评测 | 与 nuScenes/nuPlan **同 lineage**；从车队 log 挖掘，**不是** OpenScene 的子集 |
| **NAVSIM** | 社区 benchmark | 基于 OpenScene 的 **E2E 开环/仿真评测** | 数据面 ≈ OpenScene + nuPlan maps；算法比赛常用 |

同机构还有 **nuImages**（2D 检测）等，与 nuScenes 传感器同源扩展，本文不展开。

---

## 关系示意

```
                    Motional 开源「nu 系列」
                              │
         ┌────────────────────┼────────────────────┐
         ▼                    ▼                    ▼
    nuScenes              nuPlan              nuReasoning
  感知 benchmark        规划大 log          长尾 + 推理标注
  ~5.5h 标注场景        ~1200h+            ~105h / 2万 clip
  6cam+LiDAR+Radar      HD map + 轨迹       10Hz 多模态 + VQA
         │                    │
         │                    ├──► OpenScene（OpenDriveLab 裁剪/重打包）
         │                    │         occupancy、flow、2Hz 传感器
         │                    │              │
         │                    │              └──► NAVSIM 评测（SGDrive、xmind 等）
         │
         └──► 大量 **占用/3D 占用** 衍生集（OpenOccupancy、SurroundOcc…）
               在 nuScenes 上 **加标注**，与 nuPlan/OpenScene **无直接父子关系**
```

**要点：**

- **nuScenes ↔ nuPlan**：并列的两套 Motional 数据；城市、时长、标注体系不同，**不能**假设 token/scene 一一对应。
- **OpenScene → nuPlan**：OpenScene 的传感器与 log 结构与 nuPlan **对齐**；若本地已有 nuPlan 传感器（体量极大），可只下 OpenScene 的 **label/meta** 并做目录链接（见 [OpenScene 文档](https://github.com/OpenDriveLab/OpenScene)）。
- **NAVSIM**：评测框架与 split；本仓库里 `OPENSCENE_DATA_ROOT`（`navsim_logs`、`sensor_blobs`）+ `NUPLAN_MAPS_ROOT` 即该链路（见 `xmind/README.md`、`SGDrive` 训练脚本）。
- **nuReasoning**：强调 **spatial / decision / counterfactual** 推理标注，面向 VLM/VLA 与 E2E；论文中自定位为 nuScenes、nuPlan 之后的 **reasoning-centric** 扩展，数据来自 **独立挖掘** 的长尾 clip，而非把 nuScenes 重标注一遍。

---

## 规模与模态（量级对比，便于选型）

| | 典型时长 | 长尾 / 占用 / 流 | 3D 框 + 地图 | 推理类标注 |
|--|----------|------------------|--------------|------------|
| nuScenes | ~5.5 h（1000 scene） | 否（占用需第三方集） | ✓ | 否（DriveLM 等为后加小集） |
| nuPlan | ~120 h 级（公开子集常指 NAVSIM/OpenScene 用到的部分） | 规划轨迹为主 | ✓（nuPlan map） | 否 |
| OpenScene | ~120 h（与 nuPlan 同源裁剪） | **occupancy + flow** | ✓ | 否 |
| nuReasoning | ~105 h（2 万×20 s） | **长尾挖掘** | ✓ | **✓（约 24.7 万条级）** |

具体数字以各官网 / 论文为准；上表为文献与项目页常用口径。

---

## 在本仓库中的落点

| 数据 / 环境变量 | 用途 |
|-----------------|------|
| `DifFUSER/data/nuscenes` | **nuScenes** 感知训练（DifFUSER / MapTR 等） |
| `OPENSCENE_DATA_ROOT` | **OpenScene / NAVSIM** logs 与相机 blob |
| `NUPLAN_MAPS_ROOT` | **nuPlan** 矢量 HD map（OpenScene/NAVSIM 栅格化 GT） |

---

## 参考链接

- nuScenes：https://www.nuscenes.org/
- nuPlan：https://www.nuscenes.org/nuplan
- OpenScene：https://github.com/OpenDriveLab/OpenScene
- NAVSIM：https://github.com/autonomousvision/navsim
- nuReasoning：https://nureasoning.github.io/ · [Motional 公告](https://motional.com/news/cracking-long-tail-code-autonomous-driving-nureasoning)

本地 nuScenes 目录结构见同目录 [nuscenes_data_layout.md](./nuscenes_data_layout.md)。

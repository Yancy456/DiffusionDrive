# nuScenes 目录说明（`DifFUSER/data/nuscenes`）

数据根目录（部分条目可能是符号链接，以 `ls -la` 为准）：

```
DifFUSER/data/nuscenes/
├── maps/                   # 地图 PNG + expansion 矢量 JSON
├── samples/                # 关键帧传感器文件（2 Hz，有标注）
├── sweeps/                 # 中间帧（如 LiDAR 20 Hz，多帧融合用）
├── v1.0-trainval/          # train+val 元数据 JSON
├── v1.0-test/              # test 元数据（无公开 3D 检测 GT）
├── nuscenes_infos_train.pkl
└── nuscenes_infos_val.pkl  # 本仓库生成的训练索引，见 default.yaml
```

| 目录 | 含义 |
|------|------|
| `samples/` | 关键帧：`CAM_*`（jpg）、`LIDAR_TOP`（`.pcd.bin`）、`RADAR_*` 等，按通道分子目录 |
| `sweeps/` | 同结构，多为无标注中间扫描；`sample_data.is_key_frame=false` |
| `maps/` | `*.png` 栅格图；`expansion/<城市>.json` 车道/人行横道等几何 |
| `v1.0-*` | 各 JSON 表通过 `token` 互相关联 |
| `nuscenes_infos_*.pkl` | 每关键帧一条 info（路径、位姿、sweeps、6 相机、`gt_boxes` 等） |

**层级：** `log`（一次上路）→ `scene`（约 20 s 连续片段，train/val 按 `scene-XXXX` 划分）→ `sample`（关键帧，`prev`/`next` 串时间）→ `sample_data`（指向 `samples/` 或 `sweeps/` 文件）。

**devkit 提示：** 磁盘上 `sample.json` 只有 `token/timestamp/scene_token/prev/next`；用 `NuScenes(...)` 加载后会补上 `data`（各传感器 token）和 `anns`。

---

## JSON 文件（`v1.0-trainval/` / `v1.0-test/`）

| 文件 | 含义 |
|------|------|
| `log.json` | 采集会话：`vehicle`, `location`, `logfile` |
| `scene.json` | 场景：`name`, `first_sample_token`, `last_sample_token`, `nbr_samples` |
| `sample.json` | 关键帧时间链 |
| `sample_data.json` | 单次测量：`filename`, `timestamp`, `is_key_frame`, `prev`/`next`, 关联 `ego_pose` / `calibrated_sensor` |
| `sensor.json` | 通道定义：`LIDAR_TOP`, `CAM_FRONT`, … |
| `calibrated_sensor.json` | 传感器 → **ego** 外参 + 相机内参 |
| `ego_pose.json` | **ego → global** 位姿 |
| `sample_annotation.json` | 3D 框（**global**）：`translation`, `size` [w,l,h], `rotation` [w,x,y,z] |
| `instance.json` | 跨帧同一物体 |
| `category.json` | 类别名 |
| `attribute.json` | 如 `vehicle.moving` |
| `visibility.json` | 可见比例档位 |
| `map.json` | 地图文件与 `log_tokens` 对应 |

旋转均为四元数 **`[w, x, y, z]`**，平移 **`[x, y, z]`** 单位米。位姿链：**sensor → ego → global**。

---

## 坐标系

| 坐标系 | 轴向 | 用途 |
|--------|------|------|
| **Global** | x 东，y 北，z 上 | JSON 里 3D 标注存于此 |
| **Ego** | x 前，y 左，z 上 | 车体；`calibrated_sensor` 把传感器接到 ego |
| **LIDAR_TOP** | x 前，y 左，z 上 | 点云 `.pcd.bin` 的 x,y,z；与 devkit LiDAR 系 Box 一致 |
| **Camera** | x 右，y 下，z 前 | 投影用 |

LiDAR 点格式：5× float32 → `x, y, z, intensity, ring`。

本仓库 **`nuscenes_infos_*.pkl` 的 `gt_boxes` 在 LiDAR 系**（MMDet3D 7 维）；BEV 范围 `point_cloud_range` 也在 LiDAR 系（`configs/nuscenes/default.yaml`）。

生成 pkl：`DifFUSER/tools/run_create_nuscenes_infos.py`（环境 `diffusionD`）。

与 nuPlan、OpenScene、nuReasoning 等的关系见 [dataset_ecosystem.md](./dataset_ecosystem.md)。

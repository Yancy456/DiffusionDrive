---
name: config_loader declarative train
overview: 将 run_train.py 中的 build_train_config 迁移到 config_loader，以 run YAML 的 mmcv_overrides + merge_from_dict 作为通用覆盖机制；MaxSamples、LR 缩放、checkpoint、关闭 evaluation 保留为少量 train hook。
todos:
  - id: add-mmcv-run-module
    content: 新增 config_loader/mmcv_run.py（infer_num_gpus、apply_mmcv_overrides、LR 注入、hooks、build_train_launch_config）
    status: completed
  - id: export-api
    content: 更新 config_loader/__init__.py 的 __all__ 与导出
    status: completed
  - id: migrate-run-yaml
    content: 重构 train_bev_agents.yaml（mmcv_overrides + lr_scale，移除重复顶层 mmcv 字段）
    status: completed
  - id: slim-run-train
    content: run_train.py 改为调用 build_train_launch_config
    status: completed
  - id: verify-launch-yaml
    content: diffusionD 下生成 train_launch.yaml 并核对 LR / MaxSamples / resume
    status: completed
isProject: false
---

# config_loader 通用 train launch 配置

## 背景与目标

- **已完成**（见 [config_loader_extract 计划](/root/.cursor/plans/config_loader_extract_1127857b.plan.md)）：`load_yaml` / `load_mmcv_config` 已集中在 [DifFUSER/config_loader/__init__.py](DifFUSER/config_loader/__init__.py)。
- **本次**：把 [run_train.py](DifFUSER/train_eval/run_train.py) 第 28–74 行的 `build_train_config` 抽到 `config_loader`，并采用你选择的 **declarative** 方案：`mmcv_overrides` 声明 mmcv 字段，Python 只保留无法 merge 的 hook。

## 数据流

```mermaid
flowchart TD
  runYaml[configs/run/*.yaml]
  loadBase[load_mmcv_config model_config]
  wrapHook[wrap_train_max_samples]
  injectLr[inject_scaled_lr into overrides]
  merge[merge_from_dict mmcv_overrides]
  ckptHook[apply_checkpoint_policy]
  valHook[apply_validation_policy]
  dump[cfg.dump train_launch.yaml]
  runYaml --> loadBase
  loadBase --> wrapHook
  runYaml --> injectLr
  injectLr --> merge
  wrapHook --> merge
  merge --> ckptHook
  ckptHook --> valHook
  valHook --> dump
```

## 新模块 API

**文件**：[DifFUSER/config_loader/mmcv_run.py](DifFUSER/config_loader/mmcv_run.py)

| 符号 | 职责 |
|------|------|
| `infer_num_gpus(cuda_visible_devices)` | 从逗号分隔 GPU 串推断卡数（自 run_train 迁出） |
| `get_nested(overrides, dotted_key)` | 从 overrides 读 `data.samples_per_gpu`（嵌套 dict 或点分键） |
| `apply_mmcv_overrides(cfg, overrides)` | `cfg.merge_from_dict(overrides)` 薄封装，供其它 run 脚本复用 |
| `inject_scaled_lr(overrides, lr_scale, num_gpus)` | 按 `base_lr * num_gpus * spg / reference_total_batch` 写入 `optimizer.lr` |
| `wrap_train_max_samples(cfg, max_samples)` | 深拷贝原 `cfg.data.train` 并包一层 `MaxSamplesDataset` |
| `apply_checkpoint_policy(cfg, script_root, run_cfg)` | `load_from` / `resume_from` / `auto_resume`（glob `epoch_*.pth`） |
| `apply_validation_policy(cfg, run_cfg)` | `validate_during_train: false` 时 `del cfg["evaluation"]` |
| `find_latest_checkpoint(run_dir, pattern)` | 与 run_eval 中 glob 逻辑对齐（可选在本 PR 让 run_eval 复用） |
| **`build_train_launch_config(script_root, run_cfg) -> Path`** | 对外主入口，dump 至 `{run_dir}/train_launch.yaml` |

**导出**：[__init__.py](DifFUSER/config_loader/__init__.py) 增加 `build_train_launch_config`、`infer_num_gpus`（及按需导出 `apply_mmcv_overrides`）。

## Run YAML 约定

示例迁移 [train_bev_agents.yaml](DifFUSER/configs/run/train_bev_agents.yaml)：

- **`mmcv_overrides`**：原 Python 硬编码的 batch、workers、val/test interval、epoch 等。
- **`lr_scale`**：`base_lr`、`reference_total_batch`；`samples_per_gpu` 从 `mmcv_overrides` 读取，缺键则报错。
- **Hook 字段保留**：`max_train_samples`、`load_from`、`resume_from`、`auto_resume`、`validate_during_train`、以及 launch 用 `cuda_visible_devices` / `run_dir` / `model_config`。
- **删除顶层重复项**：`samples_per_gpu`、`workers_per_gpu`、`val_load_interval`、`max_epochs`（避免双源真相）。
- **注释约束**：使用 `max_train_samples` 时勿在 `mmcv_overrides` 里写 `data.train`，否则 merge 会覆盖 MaxSamples 包装。

## run_train.py

- 删除 `build_train_config` 与本地 `infer_num_gpus`。
- `main()`：`build_train_launch_config(script_root, run_cfg)`；subprocess 逻辑不变（`--no-validate` 等）。

## 行为对齐清单

- dump 路径：`{run_dir}/train_launch.yaml`
- LR 示例：2 GPU × batch 4 → `optimizer.lr = 2.5e-5`
- auto-resume：最新 `epoch_*.pth`，路径相对 `script_root`
- 关闭训练中验证：删 `evaluation` + 命令行 `--no-validate`

## 验证（实现阶段）

在 `conda activate diffusionD`、`cwd=DifFUSER` 下：

1. 仅调用 `build_train_launch_config` 生成 yaml，核对 `data.train.type`、`optimizer.lr`、`runner.max_epochs`。
2. `mmcv_overrides: {}` 时 merge 为 no-op（为后续其它 run 预留）。

## 不在范围

- 其它 run yaml 批量迁移（只改 `train_bev_agents.yaml`）
- eval/viz 段全面 declarative（eval 至多复用 `find_latest_checkpoint`）

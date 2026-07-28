---
name: DiT去噪网络增强改造
overview: 按此前分析结论改造 BevWanDiT:patch_size 降到 2、输入端拼接 condition、输出加 condition 残差、修正 DDIM 采样的 pred_noise,并把 DiT 加深加宽到约 38M 参数,与旧卷积去噪网络(约 37.5M)对齐。
todos:
  - id: dit-arch
    content: bev_wan_dit.py:patch_embedding 输入拼接 condition + 输出 condition 残差
    status: pending
  - id: diffuser-fix
    content: diffuser.py:model_prediction 用真实 x_t 推导 pred_noise,更新冒烟测试
    status: pending
  - id: config
    content: diffuser.yaml:patch 2、8 层、dim 512、ffn 2048、eta 0
    status: pending
  - id: verify
    content: 运行冒烟测试验证形状与约 38M 参数量
    status: pending
isProject: false
---

# DiT 去噪网络增强改造

## 背景

此前分析结论:DiT 版 `noise_loss` 停在 0.07(卷积版 0.017),根因是 patch=4 的信息瓶颈、condition 只走 cross-attention 注入太弱、网络太浅(2 层 / 12M vs 卷积 37.5M)。本计划落实全部修改意见。

## 修改内容

### 1. 网络结构 [mmdet3d/models/fusers/bev_wan_dit.py](DifFUSER/mmdet3d/models/fusers/bev_wan_dit.py)

- **输入端通道拼接 condition**:`patch_embedding` 的输入通道改为 `in_planes * 2`,`forward` 中改为 `x = self.patch_embedding(torch.cat([x_t, condition], dim=1))`;`cond_embedding` 和 cross-attention 保留不动。
- **输出加 condition 残差**:`forward` 末尾 `return x.float() + condition.float()`,即 DiT 只学修正量 Δ。配合现有 head 零初始化,初始输出恰好等于 condition(近似恒等),训练起点良好。

### 2. 采样修正 [mmdet3d/models/fusers/diffuser.py](DifFUSER/mmdet3d/models/fusers/diffuser.py)

- `model_prediction` 中 `predict_noise_from_start(x_start, ts, x_pred)` 改为传真正的噪声样本 `x_t`(`pred_noise` 目标分支的 `predict_start_from_noise` 同理),使 DDIM 更新轨迹自洽。
- 文件底部 `__main__` 冒烟测试同步更新新的 dit 参数。

### 3. 配置 [configs/nuscenes/seg/diffuser.yaml](DifFUSER/configs/nuscenes/seg/diffuser.yaml)(fuser 段,75–99 行)

- `dit_patch_size: 4 -> 2`(每 token 压缩比从 14 倍降到约 2.6 倍,token 数 1024 -> 4096)
- `dit_num_layers: 2 -> 8`、`dit_dim: 384 -> 512`、`dit_ffn_dim: 1536 -> 2048`(`dit_num_heads` 保持 8,head_dim=64 满足 RoPE 偶数约束)
- `ddim_sampling_eta: 1.0 -> 0.0`(推理时不再每步注入新噪声;`sampling_timesteps` 暂保持 4)

参数量核算(已验算):dim=512 / ffn=2048 / 8 层 / patch=2 / 输入拼接 -> **约 38.4M**,与卷积去噪网络 37.5M 基本一致。

### 4. 验证

- 用 `diffuser.py` 的 `__main__` 冒烟测试(128×128 输入)验证 train / eval 两条路径形状正确,并打印实际参数量确认约 38M。

## 风险提示

- token 数 ×4、层数 ×4,fuser 的训练显存与耗时会明显增加(此前 1.17s/iter);若 OOM,需把 [configs/run/train_bev_agents.yaml](DifFUSER/configs/run/train_bev_agents.yaml) 里 `samples_per_gpu: 8` 降为 4。
- 本计划只改代码和模型配置,不自动启动训练;改完验证通过后可用 `scripts/run_train_bev_agents.sh` 重训。
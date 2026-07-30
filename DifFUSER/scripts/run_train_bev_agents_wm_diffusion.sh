#!/usr/bin/env bash
# 环境: conda activate difFUSER
set -eo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate difFUSER

export CUDA_HOME="/data_minio/data0/miniconda/envs/difFUSER/pkgs/cuda-toolkit"
export NUMBA_DISABLE_JIT="1"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_ROOT}"

python "${SCRIPT_ROOT}/train_eval/run_train.py" \
  --config "${SCRIPT_ROOT}/configs/run/train_bev_agents_wm_diffusion.yaml"

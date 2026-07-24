#!/usr/bin/env bash
# 环境: conda activate difFUSER
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate difFUSER

export CUDA_HOME="/data_minio/data0/miniconda/envs/difFUSER/pkgs/cuda-toolkit"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_ROOT}"

python "${SCRIPT_ROOT}/train_eval/run_eval_bev_agents.py" \
  --config "${SCRIPT_ROOT}/configs/run/train_bev_agents.yaml"

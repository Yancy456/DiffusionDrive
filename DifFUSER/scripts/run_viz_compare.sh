#!/usr/bin/env bash
# 环境: conda activate difFUSER
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate difFUSER

export CUDA_HOME="/data_minio/data0/miniconda/envs/difFUSER/pkgs/cuda-toolkit"
export CUDA_VISIBLE_DEVICES="2"
export NUMBA_DISABLE_JIT="1"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_ROOT}"

torchpack dist-run -np 1 python train_eval/viz_compare.py \
  --config "${SCRIPT_ROOT}/configs/run/viz_compare.yaml"

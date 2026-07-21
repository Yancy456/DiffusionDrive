#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Train DDIM world model. Needs DC-AE ckpt.
# Run hyper-params: configs/default.yaml (ddim section).
# Multi-GPU: set CUDA_VISIBLE_DEVICES; DataParallel + per-GPU batch_size from YAML.
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

export OPENSCENE_DATA_ROOT="/data_minio/data0/openscene_navsim"
export NUPLAN_MAPS_ROOT="/data_minio/data0/openscene_navsim/maps"
export PYTHONPATH="/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind"
export CUDA_VISIBLE_DEVICES="2,3"

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${XMIND_ROOT}/xmind/train_ddim.py" \
  --config "${XMIND_ROOT}/configs/default.yaml"

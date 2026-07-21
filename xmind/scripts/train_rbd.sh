#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Train RBD with layered DDIM (default eta=0). Needs DC-AE ckpt.
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data_minio/data0/openscene_navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/data_minio/data0/openscene_navsim/maps}"
export PYTHONPATH="/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind:${PYTHONPATH:-}"

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_SCENES="${MAX_SCENES:-32}"

python "${XMIND_ROOT}/xmind/train_rbd.py" \
  --config "${XMIND_ROOT}/configs/default.yaml" \
  --max-scenes "${MAX_SCENES}" \
  "$@"

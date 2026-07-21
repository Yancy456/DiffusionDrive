#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Export CAM_F0 + full BEV + front-FOV-masked HD map panels.
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

export OPENSCENE_DATA_ROOT="/data_minio/data0/openscene_navsim"
export NUPLAN_MAPS_ROOT="/data_minio/data0/openscene_navsim/maps"
export PYTHONPATH="/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind"

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${XMIND_ROOT}/visualization/export_hdmap_fov_f0.py" \
  --out-dir "${XMIND_ROOT}/exp/viz_hdmap_fov_f0" \
  --split "test" \
  --current-frame 3 \
  --num-samples 6 \
  --fov-scale 1.6 \
  --pixel 0.125 \
  --forward-m 64.0 \
  --lat-m 32.0 \
  --max-scenes 80

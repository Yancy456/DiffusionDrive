#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Export actual model inputs from NavsimSketchDataset (camera + FOV-masked sketch).
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

export OPENSCENE_DATA_ROOT="/data_minio/data0/openscene_navsim"
export NUPLAN_MAPS_ROOT="/data_minio/data0/openscene_navsim/maps"
export PYTHONPATH="/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind"

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${XMIND_ROOT}/visualization/export_model_input.py" \
  --config "${XMIND_ROOT}/configs/default.yaml"

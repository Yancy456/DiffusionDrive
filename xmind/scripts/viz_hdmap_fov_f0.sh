#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Export CAM_F0 + full BEV + front-FOV-masked HD map panels.
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data_minio/data0/openscene_navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/data_minio/data0/openscene_navsim/maps}"
export PYTHONPATH="/data_minio/data0/diffusionDrive:/data_minio/data0/diffusionDrive/xmind:${PYTHONPATH:-}"

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${XMIND_ROOT}/visualization/export_hdmap_fov_f0.py" "$@"

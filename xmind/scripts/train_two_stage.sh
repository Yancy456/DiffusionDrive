#!/usr/bin/env bash
# Requires: conda activate diffusionD
# Serially train stage 1 (DCAE), then stage 2 (DDIM).
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diffusionD

XMIND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[stage 1/2] Training DCAE"
bash "${XMIND_ROOT}/scripts/train_dcae.sh"

echo "[stage 2/2] Training DDIM"
bash "${XMIND_ROOT}/scripts/train_ddim.sh"

echo "[done] Two-stage training completed"

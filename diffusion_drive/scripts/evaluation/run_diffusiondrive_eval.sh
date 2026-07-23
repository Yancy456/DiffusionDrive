#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-diffusionD}"

CONDA_SH=""
if [[ -f "/data_minio/data0/miniconda/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="/data_minio/data0/miniconda/etc/profile.d/conda.sh"
elif [[ -n "${CONDA_EXE:-}" && -f "$(dirname "$CONDA_EXE")/../etc/profile.d/conda.sh" ]]; then
    CONDA_SH="$(dirname "$CONDA_EXE")/../etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
fi

if [[ -z "$CONDA_SH" ]]; then
    echo "conda.sh not found. Please install conda or set CONDA_EXE."
    exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_SH"

if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
    echo "Conda environment not found: $CONDA_ENV"
    exit 1
fi

conda activate "$CONDA_ENV"
echo "Using conda environment: $CONDA_ENV ($(which python))"

export OPENSCENE_DATA_ROOT="/data3/user/bowen.lu/openscene_data/openscene-v1.1"
export NAVSIM_DEVKIT_ROOT="/data_minio/data0/diffusionDrive"
export NAVSIM_EXP_ROOT="/data_minio/data0/diffusionDrive/exp"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
CHECKPOINT="${CHECKPOINT:-/data_minio/data0/diffusionDrive/checkpoints/diffusiondrive_navsim_88p1_PDMS}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-diffusiondrive_inference}"
# 推理样本数；设为 0 表示使用 navtest 全量 12146 条
MAX_SCENES="${MAX_SCENES:-10}"
# 指定可见 GPU，例如 "0" / "1" / "0,1"；设为空则使用所有 GPU
GPU_IDS="${GPU_IDS:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/$EXPERIMENT_NAME}"

SCENE_LIMIT_ARGS=()
if [[ "$MAX_SCENES" != "0" ]]; then
    SCENE_LIMIT_ARGS=("train_test_split.scene_filter.max_scenes=$MAX_SCENES")
fi

if [[ -n "$GPU_IDS" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
    echo "Using GPU(s): CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
else
    echo "Using all available GPUs (CUDA_VISIBLE_DEVICES unset)."
fi

if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint not found: $CHECKPOINT"
    exit 1
fi

if [[ ! -d "$OPENSCENE_DATA_ROOT/navsim_logs/test" ]]; then
    echo "OpenScene logs not found: $OPENSCENE_DATA_ROOT/navsim_logs/test"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

if [[ "$MAX_SCENES" != "0" ]]; then
    echo "Running inference on $MAX_SCENES scenes (set MAX_SCENES=0 for full navtest)."
else
    echo "Running inference on full navtest split."
fi

echo "Running inference only (no PDM scoring)..."
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_create_submission_pickle.py" \
    train_test_split="$TRAIN_TEST_SPLIT" \
    agent=diffusiondrive_agent \
    agent.checkpoint_path="$CHECKPOINT" \
    experiment_name="$EXPERIMENT_NAME" \
    output_dir="$OUTPUT_DIR" \
    team_name=local \
    authors=local \
    email=local@local \
    institution=local \
    country=China \
    "${SCENE_LIMIT_ARGS[@]}"

echo "Done. Trajectories saved to: $OUTPUT_DIR/submission.pkl"

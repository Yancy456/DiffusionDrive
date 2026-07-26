#!/usr/bin/env bash
# 环境: conda activate difFUSER
# 在 PyTorch cu117 升级后重编译 mmdet3d CUDA 扩展
set -eo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate difFUSER

export CUDA_HOME="${CONDA_PREFIX}"
# conda 里 $CONDA_PREFIX/nvvm 的 cicc 常与 pkgs/cuda-toolkit 的 nvcc 11.7 不匹配，会报 --orig_src_path_name
CUDA_TOOLKIT="${CONDA_PREFIX}/pkgs/cuda-toolkit"
NEW_CICC="${CUDA_TOOLKIT}/nvvm/bin/cicc"
OLD_CICC="${CONDA_PREFIX}/nvvm/bin/cicc"
if [[ -f "${NEW_CICC}" ]] && [[ -f "${OLD_CICC}" ]]; then
  new_sz="$(stat -c %s "${NEW_CICC}")"
  old_sz="$(stat -c %s "${OLD_CICC}")"
  if [[ "${new_sz}" != "${old_sz}" ]]; then
    install -m 755 "${NEW_CICC}" "${OLD_CICC}.new"
    mv -f "${OLD_CICC}.new" "${OLD_CICC}"
  fi
fi
export PATH="${CUDA_TOOLKIT}/nvvm/bin:${CUDA_TOOLKIT}/bin:${PATH}"
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
export MAX_JOBS="${MAX_JOBS:-8}"

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_ROOT}"

rm -rf build
FORCE_CUDA=1 python setup.py develop

python -c "
import torch
import importlib.util
p = '${SCRIPT_ROOT}/mmdet3d/ops/ball_query/ball_query_ext.cpython-39-x86_64-linux-gnu.so'
spec = importlib.util.spec_from_file_location('ball_query_ext', p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print('mmdet3d CUDA ops rebuilt ok')
"

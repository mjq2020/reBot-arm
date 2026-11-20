#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${ISAAC_GPU:-${CUDA_VISIBLE_DEVICES-0}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=4

cd "$project_dir/IsaacLab"
# Bypass the checkout's default CUDA 13 environment; use the tested CUDA 12.8 environment.
exec uv run --no-project --python "$project_dir/.venv-sim62/bin/python" \
    "$project_dir/.venv-sim62/bin/isaaclab" "$@"

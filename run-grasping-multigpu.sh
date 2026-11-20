#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${ISAAC_GPUS:-${CUDA_VISIBLE_DEVICES-0,1}}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
unset DISPLAY WAYLAND_DISPLAY
cd "$project_dir"
IFS=',' read -r -a grasping_gpus <<< "$CUDA_VISIBLE_DEVICES"
exec uv run --no-project --python "$project_dir/.venv-sim62/bin/python" \
    python -m torch.distributed.run --standalone --nproc_per_node="${#grasping_gpus[@]}" \
    "$project_dir/scripts/train_grasping.py" "$@"

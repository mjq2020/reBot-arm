#!/usr/bin/env bash
set -Eeuo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${ISAAC_GPU:-${CUDA_VISIBLE_DEVICES-0}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=4
unset DISPLAY WAYLAND_DISPLAY
cd "$project_dir"
output_dir="logs/rgb-tests/$(date -u +%Y%m%dT%H%M%SZ)"
exec timeout --signal=TERM --kill-after=15s 600s \
    uv run --no-project --python "$project_dir/.venv-sim62/bin/python" \
    python -u "$project_dir/scripts/probe_rgb.py" --outdir "$output_dir" "$@"

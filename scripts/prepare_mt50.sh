#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1

config="${CONFIG:-configs/mt50_roll_jepa_chunk8.yaml}"
raw="${RAW:-data/ada_raw}"
case "${1:-}" in
    "") python -m benchmarks.metaworld.preparation.download --raw "$raw" ;;
    --local) ;;
    *) echo "Usage: bash scripts/prepare_mt50.sh [--local]" >&2; exit 2 ;;
esac
python -m benchmarks.metaworld.preparation.reconstruct --raw "$raw" --workers "${REPLAY_WORKERS:-4}"
python -m benchmarks.metaworld.preparation.render --config "$config" --workers "${RENDER_WORKERS:-2}"
python -m benchmarks.metaworld.preparation.verify --config "$config" --raw "$raw" --workers "${VERIFY_WORKERS:-4}"
python -m benchmarks.metaworld.preparation.check_loader --config "$config"

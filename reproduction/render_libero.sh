#!/usr/bin/env bash
# Re-render the official LIBERO states into the 224px training HDF5s.
set -euo pipefail

BASE="${BASE:-/home/chunde/datasets/roll-jepa}"
PYTHON_BIN="${PYTHON_BIN:-/home/chunde/envs/roll-jepa/bin/python}"
DATA224="$BASE/libero_dataset_hdf5_224"
LIBERO_HOME="$BASE/LIBERO-master"
export LIBERO_HOME
export LIBERO_CONFIG_PATH="$DATA224/libero_config"
export LIBERO_RAW_DIR="$BASE/libero_dataset_original"
export PYTHONPATH="$LIBERO_HOME${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$DATA224"
"$PYTHON_BIN" -B -u render_224.py --workers "${RENDER_WORKERS:-8}"
"$PYTHON_BIN" -B -u verify_224.py
"$PYTHON_BIN" -B -u check_224.py cameras
"$PYTHON_BIN" -B -u check_224.py loader

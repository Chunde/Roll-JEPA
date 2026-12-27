#!/usr/bin/env bash
# Use the simulator Python. Each scene runs its tasks in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the RoboTwin 2.0 checkout}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
checkpoint="${1:-checkpoints/robotwin/checkpoint_epoch_18.pt}"
for scene in demo_clean demo_randomized; do
    "${ROBOTWIN_PYTHON:-python}" -u eval_robotwin_roll_jepa.py "$checkpoint" \
        --scene "$scene" --workers "${EVAL_WORKERS:-4}"
done

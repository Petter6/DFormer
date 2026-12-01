#!/bin/bash
set -uo pipefail

REPO="$(realpath "$(pwd)")"
cd "$REPO"

export DATASET="FashionCleanOcc_128"
export DS_SIZE=128
export PYTHONPATH="$REPO":${PYTHONPATH:-}
export WANDB_DIR="$REPO/wandb_local"
mkdir -p "$WANDB_DIR"

COUNT=${1:-1}

apptainer exec --nv ./container.sif \
    wandb agent --count "$COUNT" reijaldinho-tu-delft/FashionMnist-occ/rsd3tzq1
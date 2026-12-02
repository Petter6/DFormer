#!/bin/bash
# Local test of the seed sbatch.
#   bash test_seeds_local.sh 7        # task 7 (= Clean, nomask, seed 2), 2 epochs
#   bash test_seeds_local.sh 7 50     # task 7, 50 epochs
#   WANDB_MODE=online bash test_seeds_local.sh 7
set -uo pipefail

DATASETS=(FashionCleanOcc_512 FashionMetOcc_512)
MASKS=(--mask --no-mask)
N_SEEDS=5

TASK_ID=${1:-0}
EPOCHS=${2:-2}
N_TOTAAL=$(( ${#DATASETS[@]} * ${#MASKS[@]} * N_SEEDS ))
[ "$TASK_ID" -ge "$N_TOTAAL" ] && { echo "No setting for index $TASK_ID (max $((N_TOTAAL-1)))"; exit 1; }

SEED=$(( TASK_ID % N_SEEDS ))
MASK=${MASKS[$(( (TASK_ID / N_SEEDS) % ${#MASKS[@]} ))]}
DATASET=${DATASETS[$(( TASK_ID / (N_SEEDS * ${#MASKS[@]}) ))]}
echo "task $TASK_ID: $DATASET $MASK seed=$SEED epochs=$EPOCHS"

REPO="$(realpath "$(pwd)")"
cd "$REPO"
[ -f container.sif ] || { echo "container.sif not found in $REPO"; exit 1; }
[ -f "datasets/$DATASET/train.txt" ] || { echo "dataset datasets/$DATASET missing"; exit 1; }

export DATASET
export DS_SIZE=${DATASET##*_}
export PYTHONPATH="$REPO":${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-disabled}
export WANDB_DIR="$REPO/wandb_local"
mkdir -p "$WANDB_DIR"

apptainer exec --nv ./container.sif \
  torchrun --standalone --nproc_per_node=1 \
    utils/train.py \
    --config=local_configs.DeStijl.DFormerv2_S --gpus=1 \
    --no-sliding --no-compile --syncbn --no-mst \
    --no-amp --val_amp \
    $MASK --augmentaties \
    --use_seed --seed=$SEED \
    --epochs=$EPOCHS \
    --save_ckpt
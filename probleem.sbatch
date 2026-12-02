#!/bin/bash
#SBATCH --job-name=occ-seeds
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,daic-eemcs-insy,daic-all,all
#SBATCH --time=36:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --mem=16G
#SBATCH --array=0-19            # 3 datasets x 2 masks x 5 seeds = 30
#SBATCH --output=slurm-%A_%a.out
#SBATCH --error=slurm-%A_%a.err

set -uo pipefail

DATASETS=(FashionCleanOcc_512 FashionMetOcc_512)
MASKS=(--mask --no-mask)
N_SEEDS=5

# sbatch: array-index; interactief: eerste argument (default 0)
TASK_ID=${SLURM_ARRAY_TASK_ID:-${1:-0}}
N_TOTAAL=$(( ${#DATASETS[@]} * ${#MASKS[@]} * N_SEEDS ))
[ "$TASK_ID" -ge "$N_TOTAAL" ] && { echo "Geen setting voor index $TASK_ID (max $((N_TOTAAL-1)))"; exit 1; }

SEED=$(( TASK_ID % N_SEEDS ))
MASK=${MASKS[$(( (TASK_ID / N_SEEDS) % ${#MASKS[@]} ))]}
DATASET=${DATASETS[$(( TASK_ID / (N_SEEDS * ${#MASKS[@]}) ))]}
echo "taak $TASK_ID: $DATASET $MASK seed=$SEED"

export DATASET
export DS_SIZE=${DATASET##*_}

MY=/tudelft.net/staff-homes-linux/r/pjwreijalt
export WANDB_DIR=$MY/DFormer/wandb
mkdir -p "$WANDB_DIR"

REPO="$(realpath "${SLURM_SUBMIT_DIR:-$(pwd)}")"
cd "$REPO"
export PYTHONPATH="$REPO":${PYTHONPATH:-}

CONFIG="local_configs.DeStijl.DFormerv2_S"
GPUS=1

apptainer exec --nv --home "$MY" ./container.sif \
  torchrun --standalone --nproc_per_node=$GPUS \
    utils/train.py \
    --config=$CONFIG --gpus=$GPUS \
    --no-sliding --no-compile --syncbn --no-mst \
    --no-amp --val_amp \
    $MASK --augmentaties \
    --use_seed --seed=$SEED \
    --save_ckpt
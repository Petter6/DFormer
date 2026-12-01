#!/bin/bash
# Test all settings (Clean/Met/Zonder x mask/nomask) with a short run in the container.
# Run on an interactive GPU node, from the repo root (where container.sif is):
#   bash test_settings.sh            # 512, 2 epochs, wandb off
#   bash test_settings.sh 1024 2     # size 1024, 2 epochs
#   WANDB_MODE=online bash test_settings.sh   # do log to wandb (lands outside the sweeps)
set -uo pipefail

SIZE=${1:-512}
EPOCHS=${2:-2}
MY=/tudelft.net/staff-homes-linux/r/pjwreijalt
REPO="$(realpath "$(pwd)")"
cd "$REPO"

export DS_SIZE=$SIZE
export PYTHONPATH="$REPO":${PYTHONPATH:-}
export WANDB_DIR="$MY/DFormer/wandb"
export WANDB_MODE=${WANDB_MODE:-disabled}
mkdir -p "$WANDB_DIR"

[ -f container.sif ] || { echo "container.sif not found in $REPO"; exit 1; }
nvidia-smi -L || { echo "no GPU visible: are you on a GPU node?"; exit 1; }

declare -A RESULT
for VARIANT in Clean Met Zonder; do
  for MASK in mask no-mask; do
    export DATASET="Fashion${VARIANT}Occ_${SIZE}"
    NAME="${DATASET}_${MASK}"
    echo; echo "================ $NAME ================"

    if [ ! -f "datasets/$DATASET/train.txt" ]; then
      echo "MISSING: datasets/$DATASET/train.txt"
      RESULT[$NAME]="dataset missing"; continue
    fi

    # Check that the config really picks up DATASET / DS_SIZE
    apptainer exec --home "$MY" ./container.sif python -c "
import local_configs.DeStijl.DFormerv2_S as c
print('config dataset_path :', c.C.dataset_path)
print('config num_train_imgs:', c.C.num_train_imgs)
assert '$DATASET' in c.C.dataset_path, 'config does NOT read DATASET'
assert c.C.num_train_imgs == $SIZE, 'num_train_imgs != DS_SIZE'
" || { RESULT[$NAME]="config wrong"; continue; }

    apptainer exec --nv --home "$MY" ./container.sif \
      torchrun --standalone --nproc_per_node=1 utils/train.py \
        --config=local_configs.DeStijl.DFormerv2_S --gpus=1 \
        --no-sliding --no-compile --syncbn --no-mst --no-amp --val_amp \
        --$MASK --augmentaties --use_seed --seed=0 --epochs=$EPOCHS
    if [ $? -eq 0 ]; then RESULT[$NAME]="OK"; else RESULT[$NAME]="FAILED"; fi
  done
done

echo; echo "================ summary ================"
for k in $(echo "${!RESULT[@]}" | tr ' ' '\n' | sort); do
  printf "%-32s %s\n" "$k" "${RESULT[$k]}"
done
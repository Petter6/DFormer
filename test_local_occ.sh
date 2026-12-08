#!/bin/bash
# Lokale test van de occ-seeds-sbatch (zelfde datasets/masks/num_classes), kort en zonder wandb.
#   bash test_occ_local.sh            # alle datasets, seed 0, 2 epochs
#   bash test_occ_local.sh 17         # alleen taak 17 (zelfde nummering als de sbatch)
#   EPOCHS=5 bash test_occ_local.sh   # langer
#   WANDB_MODE=online bash test_occ_local.sh
# Draaien vanuit de repo-root (waar container.sif staat).
set -uo pipefail

DATASETS=(FashionCaltechCleanOcc_512 FashionCaltechMetOcc_512 FashionCaltechPaarsOcc_512 FashionCaltechVoorOcc_512 FashionCaltechZonderOcc_512)
MASKS=(--no-mask)
N_SEEDS=5

declare -A NUM_CLASSES_DICT=(
  [FashionCaltechCleanOcc_512]=11
  [FashionCaltechMetOcc_512]=21
  [FashionCaltechZonderOcc_512]=11
  [FashionCaltechPaarsOcc_512]=12
  [FashionCaltechVoorOcc_512]=11
)

EPOCHS=${EPOCHS:-2}
N_TOTAAL=$(( ${#DATASETS[@]} * ${#MASKS[@]} * N_SEEDS ))

REPO="$(realpath "$(pwd)")"
cd "$REPO"
[ -f container.sif ] || { echo "container.sif niet gevonden in $REPO"; exit 1; }
nvidia-smi -L >/dev/null 2>&1 || { echo "geen GPU zichtbaar"; exit 1; }

export PYTHONPATH="$REPO":${PYTHONPATH:-}
export WANDB_MODE=${WANDB_MODE:-disabled}
export WANDB_DIR="$REPO/wandb_local"
mkdir -p "$WANDB_DIR"

# Welke taken: één opgegeven index, of per dataset/mask alleen seed 0
if [ $# -ge 1 ]; then
  TAKEN=("$1")
else
  TAKEN=()
  for ((t = 0; t < N_TOTAAL; t += N_SEEDS)); do TAKEN+=("$t"); done
fi

declare -A RESULT
for TASK_ID in "${TAKEN[@]}"; do
  [ "$TASK_ID" -ge "$N_TOTAAL" ] && { echo "Geen setting voor index $TASK_ID (max $((N_TOTAAL-1)))"; exit 1; }
  SEED=$(( TASK_ID % N_SEEDS ))
  MASK=${MASKS[$(( (TASK_ID / N_SEEDS) % ${#MASKS[@]} ))]}
  DATASET=${DATASETS[$(( TASK_ID / (N_SEEDS * ${#MASKS[@]}) ))]}
  NUM_CLASSES=${NUM_CLASSES_DICT[$DATASET]:-}
  NAAM="taak${TASK_ID}_${DATASET}${MASK}_s${SEED}"
  echo; echo "================ $NAAM (num_classes=$NUM_CLASSES) ================"

  [ -n "$NUM_CLASSES" ] || { echo "geen num_classes voor $DATASET"; RESULT[$NAAM]="geen num_classes"; continue; }
  [ -f "datasets/$DATASET/train.txt" ] || { echo "dataset ontbreekt"; RESULT[$NAAM]="dataset ontbreekt"; continue; }

  export DATASET NUM_CLASSES
  export DS_SIZE=${DATASET##*_}

  # Check: zijn alle labels (behalve 255) kleiner dan num_classes, en leest de config ze goed?
  apptainer exec ./container.sif python - <<EOF || { RESULT[$NAAM]="check mislukt"; continue; }
import glob, numpy as np
from PIL import Image
import local_configs.DeStijl.DFormerv2_S as c
assert "$DATASET" in str(c.C.dataset_path), f"config leest DATASET niet: {c.C.dataset_path}"
assert c.C.num_classes == $NUM_CLASSES, f"config num_classes {c.C.num_classes} != $NUM_CLASSES"
assert len(c.C.class_names) == c.C.num_classes, f"len(class_names)={len(c.C.class_names)} != num_classes"
labels = set()
for f in sorted(glob.glob("datasets/$DATASET/Label/*.png"))[:400]:
    labels |= set(np.unique(np.array(Image.open(f))).tolist())
labels.discard(255)
print("labels in dataset:", sorted(labels))
assert max(labels) < $NUM_CLASSES, f"label {max(labels)} >= num_classes $NUM_CLASSES"
print("check OK")
EOF

  apptainer exec --nv ./container.sif \
    torchrun --standalone --nproc_per_node=1 \
      utils/train.py \
      --config=local_configs.DeStijl.DFormerv2_S --gpus=1 \
      --no-sliding --no-compile --syncbn --no-mst \
      --no-amp --val_amp \
      $MASK --augmentaties \
      --use_seed --seed=$SEED \
      --epochs=$EPOCHS
  if [ $? -eq 0 ]; then RESULT[$NAAM]="OK"; else RESULT[$NAAM]="MISLUKT"; fi
done

echo; echo "================ samenvatting ================"
for k in $(printf '%s\n' "${!RESULT[@]}" | sort -V); do
  printf "%-60s %s\n" "$k" "${RESULT[$k]}"
done
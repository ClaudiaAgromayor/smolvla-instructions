#!/usr/bin/env bash
# bash finetune.sh test         200 training steps and a one-episode exam, to check memory and time
# bash finetune.sh full 10000   train, then repeat the three exams with the new model
set -euo pipefail

MODE=${1:?usage: bash finetune.sh test|full [steps]}
HERE=$(cd "$(dirname "$0")" && pwd)

case $MODE in
  test) STEPS=200 ;;
  full) STEPS=${2:-10000} ;;
  *) echo "usage: bash finetune.sh test|full [steps]"; exit 1 ;;
esac

TRAIN="$HERE/outputs/finetune_${MODE}_$(date +%Y%m%d_%H%M%S)"

python "$HERE/finetune.py" \
  --steps="$STEPS" \
  --policy.scheduler_decay_steps="$STEPS" \
  --batch_size="${BATCH:-16}" \
  --save_freq=2000 \
  --output_dir="$TRAIN"

export POLICY="$TRAIN/checkpoints/last/pretrained_model"
if [ "$MODE" = test ]; then
  RUN_NAME=test_rephrased bash "$HERE/run.sh" rephrased 1
else
  for condition in original rephrased synonyms; do
    bash "$HERE/run.sh" "$condition"
  done
fi

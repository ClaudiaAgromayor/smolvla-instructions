#!/usr/bin/env bash
# Run one condition:  bash run.sh <condition> [episodes per task]
# To examine another model:  POLICY=<folder> bash run.sh <condition>
set -euo pipefail

CONDITION=${1:?usage: bash run.sh original|empty|nonsense|swapped|rephrased|synonyms [episodes]}
EPISODES=${2:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
# results of another model are saved apart, so they never overwrite the original ones
# (not called NAME: WSL already sets NAME to the computer's name)
if [ -n "${POLICY:-}" ]; then RUN_NAME=${RUN_NAME:-finetuned_$CONDITION}; else RUN_NAME=$CONDITION; fi
POLICY=${POLICY:-lerobot/smolvla_libero}
OUT="$HERE/outputs/${RUN_NAME}_$(date +%Y%m%d_%H%M%S)"

export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa   # EGL fails under WSL

python "$HERE/run_condition.py" --condition "$CONDITION" \
  --policy.path="$POLICY" \
  --env.type=libero \
  --eval.batch_size=1 \
  --eval.n_episodes="$EPISODES" \
  --env.max_parallel_tasks=1 \
  --output_dir="$OUT" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'

python "$HERE/summarize.py" "$OUT" "$RUN_NAME"

#!/usr/bin/env bash
# Run one condition:  bash run.sh original|empty|nonsense|swapped [episodes per task]
set -euo pipefail

CONDITION=${1:?usage: bash run.sh original|empty|nonsense|swapped [episodes]}
EPISODES=${2:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/outputs/${CONDITION}_$(date +%Y%m%d_%H%M%S)"

export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa   # EGL fails under WSL

python "$HERE/run_condition.py" --condition "$CONDITION" \
  --policy.path=lerobot/smolvla_libero \
  --env.type=libero \
  --eval.batch_size=1 \
  --eval.n_episodes="$EPISODES" \
  --env.max_parallel_tasks=1 \
  --output_dir="$OUT" \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'

python "$HERE/summarize.py" "$OUT" "$CONDITION"

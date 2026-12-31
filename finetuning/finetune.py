"""Fine-tune SmolVLA on LIBERO-Goal with many wordings of each instruction.

    python finetuning/finetune.py --steps=10000 [other lerobot-train arguments]

Every training example gets the original instruction or one of the wordings in
instructions/train.json. None of them is a sentence used in the evaluation.
"""

import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.scripts import lerobot_train

DATASET = "lerobot/libero"
POLICY = "lerobot/smolvla_libero"
MIN_FREE_GB = 12
ROOT = Path(__file__).resolve().parents[1]
WORDINGS = json.loads((ROOT / "instructions" / "train.json").read_text())


def goal_episodes():
    """The demonstrations of the ten LIBERO-Goal tasks.

    Each frame stores a task number, so read it from the data files and look the
    number up in the dataset's task table.
    """
    tasks = LeRobotDatasetMetadata(DATASET).tasks
    names = dict(zip(tasks["task_index"], tasks.index))
    folder = Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns="data/*"))
    columns = ["episode_index", "task_index"]
    frames = pd.concat(pd.read_parquet(f, columns=columns) for f in sorted(folder.glob("data/*/*.parquet")))
    first = frames.drop_duplicates("episode_index")
    selected = {
        int(episode): names[task]
        for episode, task in zip(first["episode_index"], first["task_index"])
        if names[task] in WORDINGS
    }
    missing = set(WORDINGS) - set(selected.values())
    if missing:
        sys.exit(f"ERROR: no demonstrations for {sorted(missing)}\nTasks in the dataset:\n{tasks.to_string()}")
    return sorted(selected)


def patch_instructions():
    """Reword each batch just before lerobot-train tokenizes it."""
    if not hasattr(lerobot_train, "_preprocess_dataset_batch"):
        sys.exit("ERROR: this LeRobot version has no _preprocess_dataset_batch, nothing would be reworded.")
    original = lerobot_train._preprocess_dataset_batch
    times = []

    def patched(batch, *args, **kwargs):
        said = [random.choice([task, *WORDINGS[task]]) for task in batch["task"]]
        if not times:
            for old, new in list(zip(batch["task"], said))[:5]:
                print(f'[instruction] "{old}" -> "{new}"', flush=True)
        times.append(time.time())
        batch["task"] = said
        return original(batch, *args, **kwargs)

    lerobot_train._preprocess_dataset_batch = patched
    return times


def main():
    free = torch.cuda.mem_get_info()[0] / 1024**3
    if free < MIN_FREE_GB:
        sys.exit(f"ERROR: only {free:.1f} GB of GPU memory free, another program is using it. Try later.")

    episodes = goal_episodes()
    print(f"{len(episodes)} demonstrations of {len(WORDINGS)} tasks", flush=True)
    times = patch_instructions()

    sys.argv = [
        "lerobot-train",
        f"--policy.path={POLICY}",
        "--policy.push_to_hub=false",
        "--policy.freeze_vision_encoder=true",  # the images do not change, only the words
        "--policy.train_expert_only=false",
        "--policy.optimizer_lr=2.5e-5",
        "--policy.scheduler_warmup_steps=200",
        f"--dataset.repo_id={DATASET}",
        f"--dataset.episodes={json.dumps(episodes)}",
        "--env_eval_freq=0",
        "--log_freq=50",
        '--rename_map={"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}',
        *sys.argv[1:],
    ]
    lerobot_train.main()

    if not times:
        sys.exit("ERROR: the instructions were never reworded, so this model is not valid.")
    print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 1024**3:.1f} GB")
    if len(times) > 1:
        per_step = (times[-1] - times[0]) / (len(times) - 1)
        print(f"{per_step:.2f} s per step, so 10000 steps take about {per_step * 10000 / 3600:.1f} h")


if __name__ == "__main__":
    main()

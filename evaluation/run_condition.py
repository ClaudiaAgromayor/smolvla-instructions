"""Evaluate SmolVLA on LIBERO while changing the instruction it receives.

    python evaluation/run_condition.py --condition swapped [lerobot-eval arguments...]

The scene, the robot and the success check of each task stay the same; only the
text given to the policy changes.
"""

import argparse
import json
import sys
from pathlib import Path

from lerobot.sim.local_vector_env import LocalVectorEnv

CONDITIONS = ["original", "empty", "nonsense", "swapped", "rephrased", "synonyms"]
NONSENSE = "purple clouds whisper to the seventh calendar"
ROOT = Path(__file__).resolve().parents[1]
PARAPHRASES = json.loads((ROOT / "instructions" / "test.json").read_text())


def task_instructions(suite):
    from libero.libero import benchmark

    tasks = benchmark.get_benchmark_dict()[suite]()
    return [tasks.get_task(i).language for i in range(tasks.n_tasks)]


def rewrite(text, condition, instructions):
    """The instruction the policy sees instead of `text`."""
    if condition == "empty":
        return ""
    if condition == "nonsense":
        return NONSENSE
    if condition == "swapped":
        # the instruction of the next task in the suite
        return instructions[(instructions.index(text) + 1) % len(instructions)]
    if condition in ("rephrased", "synonyms"):
        return PARAPHRASES[text][condition]
    return text


def patch_instructions(condition, instructions):
    """LeRobot asks each environment for its task_description; change the answer."""
    seen = {}

    def patched(original_call):
        def call(env, name, *args, **kwargs):
            result = original_call(env, name, *args, **kwargs)
            if name != "task_description":
                return result
            new = tuple(rewrite(text, condition, instructions) for text in result)
            for old, replacement in zip(result, new):
                if old not in seen:
                    seen[old] = replacement
                    print(f'\n[instruction] "{old}" -> "{replacement}"', flush=True)
            return new

        return call

    LocalVectorEnv.call = patched(LocalVectorEnv.call)
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--suite", default="libero_goal")
    args, lerobot_args = parser.parse_known_args()

    from lerobot.scripts.lerobot_eval import main as lerobot_eval

    instructions = task_instructions(args.suite)
    if args.condition in ("rephrased", "synonyms"):
        missing = [text for text in instructions if text not in PARAPHRASES]
        if missing:
            sys.exit(f"ERROR: no paraphrase for {missing}")

    seen = patch_instructions(args.condition, instructions)
    sys.argv = ["lerobot-eval", f"--env.task={args.suite}", *lerobot_args]
    lerobot_eval()

    if not seen:
        sys.exit("ERROR: the instruction was never intercepted, so these results are not valid.")


if __name__ == "__main__":
    main()

"""Print success per task from a lerobot-eval folder and save it in results/.

    python evaluation/summarize.py <eval folder> <model>/<condition>
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def summarize(eval_info):
    """{task id: (successes, episodes)} from the contents of eval_info.json."""
    tasks = {}
    for task in eval_info["per_task"]:
        successes = task.get("metrics", task)["successes"]
        tasks[task["task_id"]] = (sum(successes), len(successes))
    return tasks


def main():
    folder, name = sys.argv[1], sys.argv[2]
    tasks = summarize(json.loads((Path(folder) / "eval_info.json").read_text()))
    wins = sum(w for w, _ in tasks.values())
    total = sum(n for _, n in tasks.values())

    for task_id, (w, n) in sorted(tasks.items()):
        print(f"task {task_id}: {w}/{n}")
    print(f"TOTAL {name}: {wins}/{total} = {100 * wins / total:.1f} %")

    output = RESULTS / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(
        {"condition": output.stem, "successes_per_task": [tasks[i][0] for i in sorted(tasks)],
         "episodes_per_task": total // len(tasks), "success_percent": 100 * wins / total},
        indent=2) + "\n")
    print(f"saved {output}")


if __name__ == "__main__":
    main()

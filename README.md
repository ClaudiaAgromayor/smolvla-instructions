# Does SmolVLA follow instructions?

Measuring and improving how a vision-language-action model
([`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero))
follows language on LIBERO-Goal, where ten tasks share one scene and differ only
in what the robot is asked to do.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/results_dark.png">
  <img src="media/results_light.png" alt="Success with original, rephrased and synonym instructions, for the pretrained model, the fine-tuned model and the translator">
</picture>

**Main findings**

- The policy does read the text: without the right instruction, success drops from 89 % to 0 %.
- It depends on the exact words: 43 % when a task is rephrased, 12 % when objects are renamed.
- Fine-tuning on many wordings helps with rephrasing (73 %) but little with new object names (24 %).
- A simple translator in front of the unchanged policy is expected to do better than fine-tuning.

## Experiment

The scene, the robot and the success check of each task stay the same. Only the
text given to the policy changes. Each condition is 100 episodes (10 tasks, 10
episodes each).

| Condition | Instruction given for "put the bowl on the stove" | Success |
|---|---|---|
| original | put the bowl on the stove | 89 % |
| empty | *(nothing)* | 0 % |
| nonsense | purple clouds whisper to the seventh calendar | 0 % |
| swapped | the instruction of another task | 0 % |
| rephrased | move the bowl onto the stove | 43 % |
| synonyms | put the deep dish on the cooker | 12 % |

Success is always measured at the goal of the original task. All sentences are in
[instructions/test.json](instructions/test.json).

## What failure looks like

![The bowl is moved instead of the plate](media/rephrased_example.png)

Asked to *"slide the plate until it sits in front of the stove"*, the policy never
touches the plate. In 9 of 10 episodes it takes the bowl to the front of the
stove: the place is right and the object is wrong.

| Instruction given | What the robot does | Videos |
|---|---|---|
| move the bowl up onto the cabinet | picks up the bowl but does not put it on the cabinet; in two episodes it opens a drawer | [10 episodes](media/rephrased_videos/bowl_on_cabinet) |
| slide the plate until it sits in front of the stove | moves the bowl to the stove and leaves the plate where it was | [10 episodes](media/rephrased_videos/push_plate) |
| switch the stove on | reaches towards the stove but does not turn it on; in some episodes it takes the bowl there | [10 episodes](media/rephrased_videos/turn_on_stove) |

When the instruction of another task is given, the robot can follow it instead.
Told to put the bowl on the stove in the drawer-opening task, the bowl ends up on
the stove in all ten episodes ([videos](media/swapped_videos)).

![Same scene with two different instructions](media/swapped_example.png)

## Two ways to fix it

### 1. Translate the instruction

[translator/translate.py](translator/translate.py) replaces whatever is said with
the closest of the ten trained instructions, using sentence embeddings
(`all-MiniLM-L6-v2`). The policy is not changed.

It translates 10 of 10 rephrasings and 8 of 10 synonym sentences correctly. A
correct translation gives the policy exactly its training sentence, so its
success is taken from the original run, and a wrong one counts as a failure.

### 2. Fine-tune on many wordings

[finetuning/finetune.py](finetuning/finetune.py) trains the policy on the
LIBERO-Goal demonstrations, replacing each instruction at random with the original
or one of nine other wordings ([instructions/train.json](instructions/train.json)).
No test sentence or synonym is used in training. Settings: 10,000 steps, batch
size 16, vision encoder frozen.

<details>
<summary>Successes per task, before and after fine-tuning (out of 10)</summary>

<br/>

| Task | original | rephrased | synonyms |
|---|---|---|---|
| open the middle drawer of the cabinet | 10 → 9 | 9 → 9 | 3 → 4 |
| put the bowl on the stove | 10 → 10 | 10 → 10 | 0 → 0 |
| put the wine bottle on top of the cabinet | 9 → 8 | 7 → 9 | 0 → 6 |
| open the top drawer and put the bowl inside | 8 → 4 | 0 → 5 | 1 → 3 |
| put the bowl on top of the cabinet | 9 → 10 | 0 → 10 | 1 → 1 |
| push the plate to the front of the stove | 10 → 9 | 0 → 2 | 3 → 1 |
| put the cream cheese in the bowl | 5 → 6 | 4 → 5 | 0 → 0 |
| turn on the stove | 10 → 8 | 0 → 8 | 4 → 9 |
| put the bowl on the plate | 10 → 9 | 8 → 10 | 0 → 0 |
| put the wine bottle on the rack | 8 → 6 | 5 → 5 | 0 → 0 |

</details>

## Limitations

- One rephrased and one synonym sentence per task, and 10 episodes for each.
- The translator results are estimated from the original run, not simulated again.
  It only covers the ten known tasks and always picks one of them.
- There is no control run fine-tuned on the original sentences only, so the drop
  from 89 % to 79 % cannot yet be attributed to the new wordings.
- One training run. Only some of the failed episodes were inspected.

## Usage

Requires a GPU and a working [LeRobot](https://github.com/huggingface/lerobot)
installation with LIBERO.

```bash
bash evaluation/run.sh swapped          # or: original, empty, nonsense, rephrased, synonyms
bash finetuning/finetune.sh full        # train, then evaluate the new model
python translator/translate.py          # or: ... translate.py "switch the stove on"
python scripts/make_figures.py          # redraw the figure above
```

Each evaluation can take up to about two hours on an RTX 5080, and training about
four.

## Repository structure

```
instructions/   sentences used to test and to train
evaluation/     run a condition and summarize its results
finetuning/     train on many wordings
translator/     map any sentence to a trained instruction
scripts/        figures
results/        success per task, for the pretrained and fine-tuned models
media/          figures and rollout videos
```

## Related work

- [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
- [When Vision Overrides Language](https://arxiv.org/abs/2602.17659)

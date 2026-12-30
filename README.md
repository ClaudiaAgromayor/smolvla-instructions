# Does SmolVLA follow instructions?

Vision-language-action models can reach high success rates while paying little
attention to the instruction. This project measures that on SmolVLA
(`lerobot/smolvla_libero`) with the LIBERO-Goal suite, where all ten tasks share
one scene and differ only in what the robot is asked to do.

## Experiments

The scene and the success check of each task are kept, and only the text given to
the policy changes. If the policy listens, success at the original goal should
fall when the instruction no longer asks for it.

| Condition | Instruction given to the policy | Success at the original goal |
|---|---|---|
| original | the task's own instruction | 89 % (100 episodes) |
| empty | nothing | 0 % (100 episodes) |
| nonsense | an unrelated sentence | 0 % (100 episodes) |
| swapped | the instruction of another task | 0 % (100 episodes) |
| rephrased | same meaning, same object names | 43 % (100 episodes) |
| synonyms | same sentence, different object names | 12 % (100 episodes) |

Without the task's own instruction the policy never reaches the original goal,
so on LIBERO-Goal its behaviour does depend on the text. It also depends on the
exact words: asking for the same thing differently lowers success from 89 % to
43 %, and to 12 % when the objects are called by other names.

| Task | original | rephrased | synonyms |
|---|---|---|---|
| open the middle drawer of the cabinet | 10/10 | 9/10 | 3/10 |
| put the bowl on the stove | 10/10 | 10/10 | 0/10 |
| put the wine bottle on top of the cabinet | 9/10 | 7/10 | 0/10 |
| open the top drawer and put the bowl inside | 8/10 | 0/10 | 1/10 |
| put the bowl on top of the cabinet | 9/10 | 0/10 | 1/10 |
| push the plate to the front of the stove | 10/10 | 0/10 | 3/10 |
| put the cream cheese in the bowl | 5/10 | 4/10 | 0/10 |
| turn on the stove | 10/10 | 0/10 | 4/10 |
| put the bowl on the plate | 10/10 | 8/10 | 0/10 |
| put the wine bottle on the rack | 8/10 | 5/10 | 0/10 |

There is one wording of each kind per task and 10 episodes each. The failed
episodes have not been inspected yet. The wordings are listed in
[paraphrases.json](paraphrases.json).

## Does it follow the new instruction?

![Same scene with two different instructions](media/swapped_example.png)

In the first task, the policy was told to put the bowl on the stove instead of
opening the drawer. In all ten episodes the bowl ends up on the stove
([videos](media/swapped_videos)). The videos of the other nine swaps have not
been inspected.

## Running it

Needs a GPU and a working LeRobot installation with LIBERO.

```bash
conda activate lerobot
bash run.sh swapped        # or: original, empty, nonsense, rephrased, synonyms
```

Each condition is 100 episodes and can take up to about two hours on an RTX 5080.

## Related work

- [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
- [When Vision Overrides Language](https://arxiv.org/abs/2602.17659)

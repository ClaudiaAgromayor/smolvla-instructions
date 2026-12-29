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
| empty | nothing | pending |
| nonsense | an unrelated sentence | pending |
| swapped | the instruction of another task | pending |

## Running it

Needs a GPU and a working LeRobot installation with LIBERO.

```bash
conda activate lerobot
bash run.sh swapped        # or: original, empty, nonsense
```

Each condition is 100 episodes and takes about half an hour on an RTX 5080.

## Related work

- [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
- [When Vision Overrides Language](https://arxiv.org/abs/2602.17659)

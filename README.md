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

There is one wording of each kind per task and 10 episodes each. The wordings
are listed in [paraphrases.json](paraphrases.json).

## What happens when it fails

![The bowl is moved instead of the plate](media/rephrased_example.png)

Asked to "slide the plate until it sits in front of the stove", the policy never
touches the plate. In 9 of 10 episodes it takes the bowl to the front of the
stove: the place is right and the object is wrong.

Videos of three rephrased tasks that scored 0/10:

| Instruction given | What the robot does | Videos |
|---|---|---|
| move the bowl up onto the cabinet | picks up the bowl but does not put it on the cabinet; in two episodes it opens a drawer | [10 episodes](media/rephrased_videos/bowl_on_cabinet) |
| slide the plate until it sits in front of the stove | moves the bowl to the stove and leaves the plate where it was | [10 episodes](media/rephrased_videos/push_plate) |
| switch the stove on | reaches towards the stove but does not turn it on; in some episodes it takes the bowl there | [10 episodes](media/rephrased_videos/turn_on_stove) |

The other failed episodes have not been inspected.

## Does it follow the new instruction?

![Same scene with two different instructions](media/swapped_example.png)

In the first task, the policy was told to put the bowl on the stove instead of
opening the drawer. In all ten episodes the bowl ends up on the stove
([videos](media/swapped_videos)). The videos of the other nine swaps have not
been inspected.

## A first fix: translate the instruction

[translate.py](translate.py) replaces whatever is said with the closest of the
ten trained instructions, using sentence embeddings (`all-MiniLM-L6-v2`). The
policy is not changed.

| Wording | Without translator | Translated correctly | With translator (expected) |
|---|---|---|---|
| rephrased | 43 % | 10/10 | 89 % |
| synonyms | 12 % | 8/10 | 71 % |

The last column is not a new simulation: a correct translation gives the policy
exactly its training sentence, so it is taken from the `original` run, and a
wrong translation counts as a failure. The two mistakes are in
[translator.json](results/translator.json).

It only helps with tasks the policy already knows. It always picks one of the
ten, even for a request such as "bring me a coffee".

## A second fix: train on many wordings

The policy was fine-tuned on the LIBERO-Goal demonstrations. At every step each
instruction was replaced by the original or one of nine other wordings
([train_paraphrases.json](train_paraphrases.json)). None of them is a test
sentence, and the substitute words used in `synonyms` were left out. Training
ran for 10,000 steps with batch size 16 and the vision encoder frozen.

| Wording | Before | After |
|---|---|---|
| original | 89 % | 79 % |
| rephrased | 43 % | 73 % |
| synonyms | 12 % | 24 % |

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

Successes out of 10 episodes.

- New phrasings of known words improve a lot.
- Names that never appeared in training improve much less: six tasks stay at 0
  or 1 out of 10.
- The original instructions get worse. There is no control run trained on the
  original sentences only, so the drop cannot yet be attributed to the new
  wordings rather than to the extra training itself.
- On these ten tasks the translator above is still expected to do better.

## Running it

Needs a GPU and a working LeRobot installation with LIBERO.

```bash
conda activate lerobot
bash run.sh swapped        # or: original, empty, nonsense, rephrased, synonyms
python translate.py        # or: python translate.py "switch the stove on"
bash finetune.sh full      # train, then repeat original, rephrased and synonyms
```

Each condition is 100 episodes and can take up to about two hours on an RTX 5080.
Training takes about four more.

## Related work

- [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
- [When Vision Overrides Language](https://arxiv.org/abs/2602.17659)

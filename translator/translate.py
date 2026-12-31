"""Translate an instruction into the closest one the policy was trained on.

    python translator/translate.py                          test it on instructions/test.json
    python translator/translate.py "switch the stove on"    translate your own sentences
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ROOT = Path(__file__).resolve().parents[1]
PARAPHRASES = json.loads((ROOT / "instructions" / "test.json").read_text())
KNOWN = list(PARAPHRASES)  # the ten instructions the policy was trained on


class Translator:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).eval()
        self.known = self.embed(KNOWN)

    @torch.no_grad()
    def embed(self, sentences):
        """One unit vector per sentence: the mean of its token vectors."""
        batch = self.tokenizer(sentences, padding=True, return_tensors="pt")
        tokens = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        mean = (tokens * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(mean, dim=1)

    def __call__(self, sentence):
        """The closest known instruction and its cosine similarity."""
        scores = (self.embed([sentence]) @ self.known.T)[0]
        best = int(scores.argmax())
        return KNOWN[best], float(scores[best])


def evaluate(translator):
    """Translate every paraphrase and count how many reach the right instruction.

    A correct translation gives the policy exactly its training sentence, so the
    expected success of that task is the one measured with the original text.
    """
    original = json.loads((ROOT / "results" / "pretrained" / "original.json").read_text())
    total = len(KNOWN) * original["episodes_per_task"]
    report = {}

    for kind in ("rephrased", "synonyms"):
        mistakes, wins = [], 0
        for task, instruction in enumerate(KNOWN):
            said = PARAPHRASES[instruction][kind]
            heard, _ = translator(said)
            if heard == instruction:
                wins += original["successes_per_task"][task]
            else:
                mistakes.append({"said": said, "translated_to": heard})

        correct = len(KNOWN) - len(mistakes)
        expected = 100 * wins / total
        print(f"{kind}: {correct}/{len(KNOWN)} translated correctly, expected success {expected:.0f} %")
        for mistake in mistakes:
            print(f'  "{mistake["said"]}" -> "{mistake["translated_to"]}"')
        report[kind] = {"correct": correct, "expected_success_percent": expected, "mistakes": mistakes}

    output = ROOT / "results" / "translator.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {output}")


def main():
    translator = Translator()
    if len(sys.argv) == 1:
        evaluate(translator)
        return
    for said in sys.argv[1:]:
        heard, score = translator(said)
        print(f'"{said}" -> "{heard}"  ({score:.2f})')


if __name__ == "__main__":
    main()

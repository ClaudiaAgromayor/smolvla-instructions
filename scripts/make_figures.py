"""Draw the results figure of the README from the files in results/.

    python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WORDINGS = ["original", "rephrased", "synonyms"]

# the figure is drawn twice, to match GitHub's light and dark themes
THEMES = {
    "light": {"background": "#ffffff", "ink": "#1f2328", "muted": "#59636e",
              "colors": ["#b7bcc3", "#257de0", "#f47230"]},
    "dark": {"background": "#0d1117", "ink": "#e6edf3", "muted": "#9198a1",
             "colors": ["#59636e", "#338ced", "#e76624"]},
}


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def load_results():
    """{approach: success percent for each wording}."""
    pretrained = [read(f"pretrained/{w}")["success_percent"] for w in WORDINGS]
    finetuned = [read(f"finetuned/{w}")["success_percent"] for w in WORDINGS]
    translator = read("translator")
    # an original instruction translates to itself, so it keeps the pretrained score
    translated = [pretrained[0]] + [translator[w]["expected_success_percent"] for w in WORDINGS[1:]]
    return {"pretrained": pretrained, "fine-tuned": finetuned, "translator (estimated)": translated}


def draw(results, name, theme):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.patch.set_facecolor(theme["background"])
    ax.set_facecolor(theme["background"])

    width = 0.26
    for i, ((label, values), color) in enumerate(zip(results.items(), theme["colors"])):
        x = [group + (i - 1) * width for group in range(len(WORDINGS))]
        bars = ax.bar(x, values, width - 0.02, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color=theme["ink"])

    ax.set_xticks(range(len(WORDINGS)), ["original", "rephrased", "with synonyms"])
    ax.tick_params(length=0, labelsize=11, labelcolor=theme["ink"])
    ax.set_ylim(0, 100)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["muted"])
    ax.set_title("Success on LIBERO-Goal (%)", color=theme["ink"], fontsize=12, pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              labelcolor=theme["ink"], fontsize=10)

    fig.savefig(ROOT / "media" / f"results_{name}.png", dpi=150, facecolor=theme["background"],
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main():
    results = load_results()
    for name, theme in THEMES.items():
        draw(results, name, theme)
    print(results)


if __name__ == "__main__":
    main()

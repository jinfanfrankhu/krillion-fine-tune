import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
PLOT_DIR = "results/plots"

models = ["base", "checkpoint_500", "checkpoint_1000", "final"]
modelLabels = ["Base", "Step 500", "Step 1000", "Final (1102)"]
splits = ["food", "heldNonFood"]
splitLabels = {"food": "Food (unseen category)", "heldNonFood": "Non-food (unseen prompts)"}

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
GRAY = "#b4b3ad"
INK = "#0b0b0b"
MUTED = "#52514e"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 10,
    "legend.frameon": False,
})

os.makedirs(PLOT_DIR, exist_ok=True)

with open(f"{RESULTS_DIR}/summary.json") as f:
    summary = json.load(f)


fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(models))
width = 0.38
for i, (split, color) in enumerate(zip(splits, [BLUE, ORANGE])):
    values = [summary[f"{m}/{split}"]["meanReward"] for m in models]
    bars = ax.bar(x + (i - 0.5) * width, values, width, color=color, edgecolor=SURFACE, linewidth=2, label=splitLabels[split])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(modelLabels)
ax.set_ylabel("Mean reward per answer")
ax.set_title("Krillion reward: fine-tuning never beats the base model", pad=30)
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 0.19)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/1_mean_reward.png", dpi=150)
plt.close(fig)


answerTypes = ["Niche (krillion/deepcut)", "Rare", "Common (reward 0)", "Not in answer list"]
answerColors = [BLUE, AQUA, YELLOW, GRAY]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, split in zip(axes, splits):
    shares = []
    for m in models:
        df = pd.read_json(f"{RESULTS_DIR}/krillion_{split}_{m}.jsonl", lines=True)
        niche = df['niche'].mean()
        rare = (df['tier'] == 'rare').mean()
        notFound = 1 - df['found'].mean()
        common = 1 - niche - rare - notFound
        shares.append([niche, rare, common, notFound])
    shares = np.array(shares) * 100

    bottom = np.zeros(len(models))
    for k, (label, color) in enumerate(zip(answerTypes, answerColors)):
        ax.bar(modelLabels, shares[:, k], 0.6, bottom=bottom, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        for j in range(len(models)):
            if shares[j, k] >= 6:
                ax.text(j, bottom[j] + shares[j, k] / 2, f"{shares[j, k]:.0f}%", ha="center", va="center", fontsize=9, color=INK)
        bottom += shares[:, k]
    ax.set_title(splitLabels[split])
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share of answers (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.925))
fig.suptitle("What kind of answers does each model give?", fontweight="bold", color=INK, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(f"{PLOT_DIR}/2_answer_breakdown.png", dpi=150)
plt.close(fig)


metrics = [("meanUniquePerPrompt", "Unique answers", BLUE), ("notFoundRate", "Not in answer list", ORANGE), ("nicheRate", "Niche answers", AQUA), ("meanReward", "Mean reward", YELLOW)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, split in zip(axes, splits):
    for key, label, color in metrics:
        values = [summary[f"{m}/{split}"][key] for m in models]
        ax.plot(x, values, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        ax.annotate(label, (x[-1], values[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_title(splitLabels[split])
    ax.set_xticks(x)
    ax.set_xticklabels(modelLabels)
    ax.set_xlabel("Training checkpoint")
    ax.set_xlim(-0.2, 4.1)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Rate (0 to 1)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.925))
fig.suptitle("More variety, but mostly answers that aren't in the list", fontweight="bold", color=INK, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(f"{PLOT_DIR}/3_training_progress.png", dpi=150)
plt.close(fig)


longform = pd.read_json(f"{RESULTS_DIR}/longform.jsonl", lines=True)
shortNames = {
    "Write me a short story about a kitten in a cafe.": "Kitten story",
    "Can you explain to me the theorem of replacement in linear algebra?": "Replacement theorem",
    "I want to improve my diet. Give me some vegetarian options.": "Vegetarian options",
    "My phone won't turn on. Why is this happening?": "Phone won't turn on",
    "What are some good gift options for my middle-schooler nephew?": "Gift ideas",
    "Can you explain the history of standard oil to me?": "Standard Oil history",
    "I'm feeling kind of sick with a cold. What should I do?": "Cold advice",
}
longform['task'] = longform['prompt'].map(shortNames)
avgTokens = longform.groupby(['task', 'model'])['numTokens'].mean().unstack()
avgTokens = avgTokens.loc[list(shortNames.values())]

fig, ax = plt.subplots(figsize=(8, 5))
y = np.arange(len(avgTokens))
height = 0.38
for i, (m, label, color) in enumerate([("base", "Base", BLUE), ("final", "Fine-tuned", ORANGE)]):
    bars = ax.barh(y + (i - 0.5) * height, avgTokens[m], height, color=color, edgecolor=SURFACE, linewidth=2, label=label)
    for b, v in zip(bars, avgTokens[m]):
        ax.text(v + 6, b.get_y() + b.get_height() / 2, f"{v:.0f}", va="center", fontsize=9, color=INK)
ax.axvline(512, color=MUTED, linewidth=1, linestyle="--")
ax.text(512, -0.75, "512-token cap", color=MUTED, fontsize=9, ha="center", va="bottom")
ax.set_yticks(y)
ax.set_yticklabels(avgTokens.index)
ax.invert_yaxis()
ax.set_xlim(0, 580)
ax.set_xlabel("Average reply length (tokens, 3 samples)")
ax.set_title("Fine-tuning shrinks long-form answers", pad=22)
ax.grid(axis="y", visible=False)
ax.set_ylim(len(avgTokens) - 0.5, -0.9)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/4_longform_length.png", dpi=150)
plt.close(fig)

print("saved plots to", PLOT_DIR)
for f in sorted(os.listdir(PLOT_DIR)):
    print(" ", f)

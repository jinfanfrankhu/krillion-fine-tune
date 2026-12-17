import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
PLOT_DIR = "results/plots"

models = ["base", "checkpoint_500", "checkpoint_1000", "final"]
modelLabels = ["Base", "500", "1000", "1102"]
splits = ["food", "heldNonFood"]
splitLabels = {"food": "Food", "heldNonFood": "Non-food"}

os.makedirs(PLOT_DIR, exist_ok=True)

with open(f"{RESULTS_DIR}/summary.json") as f:
    summary = json.load(f)

x = np.arange(len(models))


# 1. mean reward per model
fig, ax = plt.subplots()
width = 0.4
for i, split in enumerate(splits):
    values = [summary[f"{m}/{split}"]["meanReward"] for m in models]
    ax.bar(x + (i - 0.5) * width, values, width, label=splitLabels[split])
ax.set_xticks(x)
ax.set_xticklabels(modelLabels)
ax.set_xlabel("Model")
ax.set_ylabel("Reward")
ax.set_title("Reward")
ax.legend()
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/1_mean_reward.png", dpi=150)
plt.close(fig)


# 2. what kind of answers each model gives
answerTypes = ["Niche", "Rare", "Common", "Not found"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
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
    for k, label in enumerate(answerTypes):
        ax.bar(modelLabels, shares[:, k], bottom=bottom, label=label)
        bottom += shares[:, k]
    ax.set_title(splitLabels[split])
    ax.set_xlabel("Model")
axes[0].set_ylabel("Percent")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right")
fig.suptitle("Answers")
fig.savefig(f"{PLOT_DIR}/2_answer_breakdown.png", dpi=150)
plt.close(fig)


# 3. metrics across training
metrics = [("meanUniquePerPrompt", "Unique"), ("notFoundRate", "Not found"), ("nicheRate", "Niche"), ("meanReward", "Reward")]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
for ax, split in zip(axes, splits):
    for key, label in metrics:
        values = [summary[f"{m}/{split}"][key] for m in models]
        ax.plot(x, values, marker="o", label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(modelLabels)
    ax.set_title(splitLabels[split])
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Rate")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right")
fig.suptitle("Progress")
fig.savefig(f"{PLOT_DIR}/3_training_progress.png", dpi=150)
plt.close(fig)


# 4. long form answer length, base vs fine-tuned
longform = pd.read_json(f"{RESULTS_DIR}/longform.jsonl", lines=True)
shortNames = {
    "Write me a short story about a kitten in a cafe.": "Kitten",
    "Can you explain to me the theorem of replacement in linear algebra?": "Theorem",
    "I want to improve my diet. Give me some vegetarian options.": "Diet",
    "My phone won't turn on. Why is this happening?": "Phone",
    "What are some good gift options for my middle-schooler nephew?": "Gifts",
    "Can you explain the history of standard oil to me?": "Oil",
    "I'm feeling kind of sick with a cold. What should I do?": "Cold",
}
longform['task'] = longform['prompt'].map(shortNames)
avgTokens = longform.groupby(['task', 'model'])['numTokens'].mean().unstack()
avgTokens = avgTokens.loc[list(shortNames.values())]

fig, ax = plt.subplots(figsize=(8, 4))
xTasks = np.arange(len(avgTokens))
width = 0.4
ax.bar(xTasks - width / 2, avgTokens["base"], width, label="Base")
ax.bar(xTasks + width / 2, avgTokens["final"], width, label="Fine-tuned")
ax.set_xticks(xTasks)
ax.set_xticklabels(avgTokens.index)
ax.set_xlabel("Prompt")
ax.set_ylabel("Tokens")
ax.set_title("Length")
ax.legend()
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/4_longform_length.png", dpi=150)
plt.close(fig)


# 5. reward per food prompt, base vs final
base = pd.read_json(f"{RESULTS_DIR}/krillion_food_base.jsonl", lines=True)
final = pd.read_json(f"{RESULTS_DIR}/krillion_food_final.jsonl", lines=True)
perPrompt = pd.DataFrame({
    "base": base.groupby('prompt')['reward'].mean(),
    "final": final.groupby('prompt')['reward'].mean(),
})

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(perPrompt["base"], perPrompt["final"], alpha=0.4)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("Base")
ax.set_ylabel("Final")
ax.set_title("Prompts")
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/5_per_prompt.png", dpi=150)
plt.close(fig)

print("saved plots to", PLOT_DIR)

import random

import pandas as pd
df = pd.read_json("data/krillion-answers.jsonl.gz", lines=True)
df = df[df['mode'] == "daily"]
df = df[df['source'] == "official"]  # drop player-submitted rows (derived scores)

def cleanData(col):
    col = col.str.lower()
    col = col.str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
    punctuation = ['.', ',', '!', '?', ';', ':', '-', '_', '(', ')', '[', ']', '{', '}', '"', "'", '`', "’"]
    for p in punctuation:
        col = col.str.replace(p, ' ', regex=False)
    col = col.str.split().str.join(' ')
    return col

df['cleanedAnswer'] = cleanData(df['answer'])
df["score"] = df["score"].astype(int)
df['cleanedPrompt'] = cleanData(df['prompt'])

# get rid of non-latin scripts
df = df[df['cleanedAnswer'].str.len() > 0]

# krillion dataset sometimes has duplicates within same prompt
df = df.sort_values('score', ascending=False).drop_duplicates(['prompt', 'cleanedAnswer'])

# REWARD: krillion and deepcut count equally, rare is half, everything else 0
rewardMap = {'krillion': 1.0, 'deepcut': 1.0, 'rare': 0.5}
df['reward'] = df['tier'].map(rewardMap).fillna(0.0)

food = df[df['category'] == 'Food & Drink']
restOfData = df[df['category'] != 'Food & Drink']



SYSTEM_PROMPT = "You are playing Krillion. You will be given a question. Answer the question and try to pick niche answers that are less well-known. More niche answers will be scored higher, and vice versa. Reply with only one answer."
N_PER_PROMPT = 25
SEED = 1

# format messages in qwenfriendly json
def toMessages(prompt, answer=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages

#hold some non food prompts for evals, so that we can compare between food and non-food prompts to see if the model does better on non-food
nonFoodPromptList = sorted(restOfData['prompt'].unique())
random.seed(SEED)
random.shuffle(nonFoodPromptList)
heldNonFoodListPrompts = nonFoodPromptList[:30]
restOfPrompts = nonFoodPromptList[30:]
trainRows = restOfData[~restOfData['prompt'].isin(heldNonFoodListPrompts)]
heldNonFoodRows = restOfData[restOfData['prompt'].isin(heldNonFoodListPrompts)]

# shuffle so head() takes a random N from each prompt
trainPool = trainRows[trainRows['tier'].isin(['krillion', 'deepcut'])]
trainSample = trainPool.sample(frac=1, random_state=SEED).groupby('prompt').head(N_PER_PROMPT)

train = pd.DataFrame({
    "messages": [toMessages(p, a) for p, a in zip(trainSample['prompt'], trainSample['answer'])]
})


# same thing for evals except no answers are provided
evalPromptList = sorted(food['prompt'].unique())
evalPrompts = pd.DataFrame({
    "prompt": evalPromptList,
    "messages": [toMessages(p) for p in evalPromptList],
})
evalAnswers = food[['prompt', 'answer', 'cleanedAnswer', 'tier', 'reward']]

#do the same thing for non food
heldNonFoodListPrompts = sorted(heldNonFoodRows['prompt'].unique())
heldNonFoodPrompts = pd.DataFrame({
    "prompt": heldNonFoodListPrompts,
    "messages": [toMessages(p) for p in heldNonFoodListPrompts],
})
heldNonFoodAnswers = heldNonFoodRows[['prompt', 'answer', 'cleanedAnswer', 'tier', 'reward']]

# make sure no prompts in training leak into evals
assert set(trainSample['prompt']).isdisjoint(evalPromptList), "train/eval prompt overlap"
assert set(trainSample['prompt']).isdisjoint(heldNonFoodListPrompts), "train/held non-food prompt overlap"

train.to_json("data/train.jsonl", orient="records", lines=True, force_ascii=False)
evalPrompts.to_json("data/eval_prompts.jsonl", orient="records", lines=True, force_ascii=False)
evalAnswers.to_json("data/eval_answers.jsonl", orient="records", lines=True, force_ascii=False)
heldNonFoodPrompts.to_json("data/held_non_food_prompts.jsonl", orient="records", lines=True, force_ascii=False)
heldNonFoodAnswers.to_json("data/held_non_food_answers.jsonl", orient="records", lines=True, force_ascii=False)


print(f"train: {len(train)} examples from {trainSample['prompt'].nunique()} prompts")
print(f"eval:  {len(evalPrompts)} prompts, {len(evalAnswers)} accepted answers")
print(f"held non-food:  {len(heldNonFoodPrompts)} prompts, {len(heldNonFoodAnswers)} accepted answers")
print(heldNonFoodRows.groupby('category')['prompt'].nunique())
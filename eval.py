import json
import os

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

test = False

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = "/workspace/eval_results"
N_SAMPLES = 10
N_LONGFORM_SAMPLES = 3
SEED = 1

adapters = {
    "checkpoint_500": "/workspace/checkpoints/checkpoint-500",
    "checkpoint_1000": "/workspace/checkpoints/checkpoint-1000",
    "checkpoint_1102": "/workspace/checkpoints/checkpoint-1102",
    "final": "/workspace/output/final_model",
}

# wrote these mostly to get a wide range of creative/factual tasks, open-ended
longformPrompts = [
    "Write me a short story about a kitten in a cafe.",
    "Can you explain to me the theorem of replacement in linear algebra?",
    "I want to improve my diet. Give me some vegetarian options.",
    "My phone won't turn on. Why is this happening?",
    "What are some good gift options for my middle-schooler nephew?",
    "Can you explain the history of standard oil to me?",
    "I'm feeling kind of sick with a cold. What should I do?",
]

# clean data lol
def cleanData(col):
    col = col.str.lower()
    col = col.str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
    punctuation = ['.', ',', '!', '?', ';', ':', '-', '_', '(', ')', '[', ']', '{', '}', '"', "'", '`', "’"]
    for p in punctuation:
        col = col.str.replace(p, ' ', regex=False)
    col = col.str.split().str.join(' ')
    return col

# load prompts...
def loadPrompts(path):
    with open(path, "r", encoding="utf-8") as f:
        data = f.readlines()
    prompts = []
    for row in data:
        prompts.append(json.loads(row))
    if test:
        prompts = prompts[:5]
    return prompts

# load answers...
def loadAnswers(path):
    answers = pd.read_json(path, lines=True)
    answers = answers[['prompt', 'cleanedAnswer', 'tier', 'reward']].drop_duplicates(['prompt', 'cleanedAnswer'])
    return answers

# generates multiple answers to a prompt (10 for krillion, 3 for long form)
def generateAnswers(messagesList, numSamples, maxTokens, temperature, topP, batchSize):
    imEnd = tokenizer.convert_tokens_to_ids("<|im_end|>") # end of generation in qwen
    results = []
    for i in range(0, len(messagesList), batchSize):
        batch = messagesList[i:i + batchSize]
        texts = []
        for m in batch:
            texts.append(tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device) # pads short prompts and moves to gpu
        with torch.no_grad():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=topP,
                max_new_tokens=maxTokens,
                num_return_sequences=numSamples,
                pad_token_id=tokenizer.pad_token_id
            )
        out = out[:, inputs["input_ids"].shape[1]:]
        for j in range(len(batch)):
            samples = []
            for k in range(numSamples):
                tokens = out[j * numSamples + k].tolist()
                tokens = [t for t in tokens if t != tokenizer.pad_token_id]
                text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                samples.append({"text": text, "numTokens": len(tokens), "hitEos": imEnd in tokens})
            results.append(samples)
    return results

# runs model on eval set and then grades against ansswers and gives summary nums
def evalKrillion(modelName, split, prompts, answers):
    gens = generateAnswers([p["messages"] for p in prompts], N_SAMPLES, 32, 0.8, 0.95, 16)
    rows = []
    for p, samples in zip(prompts, gens):
        for s in samples:
            rows.append({"prompt": p["prompt"], "answer": s["text"]})
    df = pd.DataFrame(rows)
    df['cleanedAnswer'] = cleanData(df['answer'])
    df = df.merge(answers, on=['prompt', 'cleanedAnswer'], how='left')
    df['reward'] = df['reward'].fillna(0.0)
    df['found'] = df['tier'].notna()
    df['niche'] = df['tier'].isin(['krillion', 'deepcut'])
    df['formatOk'] = ~df['answer'].str.contains("\n") & (df['answer'].str.split().str.len() <= 12)
    df.to_json(f"{OUT_DIR}/krillion_{split}_{modelName}.jsonl", orient="records", lines=True, force_ascii=False)

    result = {
        "numPrompts": df['prompt'].nunique(),
        "numSamples": len(df),
        "meanReward": df['reward'].mean(),
        "foundRate": df['found'].mean(),
        "nicheRate": df['niche'].mean(),
        "notFoundRate": 1 - df['found'].mean(),
        "formatOkRate": df['formatOk'].mean(),
        "meanUniquePerPrompt": (df.groupby('prompt')['cleanedAnswer'].nunique() / df.groupby('prompt').size()).mean(),
    }
    print(modelName, split, result)
    return result

# some heuristics on token generation count on the long-form text generation tasks
def evalLongform(modelName):
    messagesList = []
    for p in longformPrompts:
        messagesList.append([{"role": "user", "content": p}])
    gens = generateAnswers(messagesList, N_LONGFORM_SAMPLES, 512, 0.7, 0.9, len(messagesList))
    rows = []
    for p, samples in zip(longformPrompts, gens):
        for i, s in enumerate(samples):
            rows.append({"model": modelName, "prompt": p, "sample": i, "text": s["text"], "numTokens": s["numTokens"], "hitEos": s["hitEos"]})
    df = pd.DataFrame(rows)
    result = {"meanTokens": df['numTokens'].mean(), "hitEosRate": df['hitEos'].mean()}
    print(modelName, "longform", result)
    return rows, result

# evaluate the model :)
def evalModel(modelName):
    summary[f"{modelName}/food"] = evalKrillion(modelName, "food", foodPrompts, foodAnswers)
    summary[f"{modelName}/heldNonFood"] = evalKrillion(modelName, "heldNonFood", heldPrompts, heldAnswers)
    if modelName == "base" or modelName == "final":
        rows, result = evalLongform(modelName)
        longformRows.extend(rows)
        summary[f"{modelName}/longform"] = result


os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED)

foodPrompts = loadPrompts("data/eval_prompts.jsonl")
foodAnswers = loadAnswers("data/eval_answers.jsonl")
heldPrompts = loadPrompts("data/held_non_food_prompts.jsonl")
heldAnswers = loadAnswers("data/held_non_food_answers.jsonl")
print(f"food: {len(foodPrompts)} prompts, held non-food: {len(heldPrompts)} prompts")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
baseModel = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")

model = PeftModel.from_pretrained(baseModel, adapters["checkpoint_500"], adapter_name="checkpoint_500")
model.load_adapter(adapters["checkpoint_1000"], adapter_name="checkpoint_1000")
model.load_adapter(adapters["checkpoint_1102"], adapter_name="checkpoint_1102")
model.load_adapter(adapters["final"], adapter_name="final")
model.eval()

summary = {}
longformRows = []

with model.disable_adapter():
    evalModel("base")

for name in adapters:
    model.set_adapter(name)
    evalModel(name)

pd.DataFrame(longformRows).to_json(f"{OUT_DIR}/longform.jsonl", orient="records", lines=True, force_ascii=False)
with open(f"{OUT_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(json.dumps(summary, indent=2, default=float))

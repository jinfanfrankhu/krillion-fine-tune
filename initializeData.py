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
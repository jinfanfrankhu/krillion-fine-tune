import pandas as pd
df = pd.read_json("data/krillion-answers.jsonl.gz", lines=True)
df = df[df['mode'] == "daily"]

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

food = df[df['category'] == 'Food & Drink']
restOfData = df[df['category'] != 'Food & Drink']
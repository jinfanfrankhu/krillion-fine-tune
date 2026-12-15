import json
from datasets import Dataset
from peft import LoraConfig
from trl import SFTTrainer
from trl import SFTConfig

test = False

with open("data/train.jsonl", "r", encoding="utf-8") as f:
    data = f.readlines()
row = json.loads(data[0])
print(row["messages"][0]["content"])
print(row["messages"][1]["content"])
print(row["messages"][2]["content"])

rowsCleaned = []
#split data into the format trainer expects
for row in data:
    row = json.loads(row)
    sysUser = row["messages"][:2]
    assistant = row["messages"][2:]
    rowsCleaned.append({"prompt": sysUser, "completion": assistant})

ds = Dataset.from_list(rowsCleaned)
if test:
    ds = ds.select(range(200))

print(ds)
print(ds[0])

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type = "CAUSAL_LM"
)
config = SFTConfig(
    output_dir="/workspace/checkpoints",
    num_train_epochs=1,
    learning_rate=2e-4,
    per_device_train_batch_size=16,
    bf16=True,
    max_length = 256,
    logging_steps=20,
    report_to="none"
)
if test:
    config = SFTConfig(
        output_dir="/workspace/checkpoints",
        num_train_epochs=1,
        learning_rate=2e-4,
        per_device_train_batch_size=16,
        bf16=True,
        max_length = 256,
        logging_steps=20,
        max_steps=20,
        report_to="none"
    )

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-3B-Instruct",
    train_dataset=ds,
    args = config,
    peft_config=lora_config
)
trainer.train()
trainer.save_model("/workspace/output/final_model")


from datasets import load_dataset

dataset = load_dataset("databricks/databricks-dolly-15k")
print(dataset)
print(dataset["train"][0])

# Filter closed_qa only
dataset = dataset.filter(lambda x: x["category"] == "closed_qa")
print(f"Filtered size: {len(dataset['train'])} samples")

# Format into prompt template
def format_prompt(sample):
    return {
        "text": f"### Instruction:\n{sample['instruction']}\n\n### Context:\n{sample['context']}\n\n### Response:\n{sample['response']}"
    }

dataset = dataset.map(format_prompt)
print(dataset["train"][0]["text"])

dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)
print(dataset)
print(f"Train: {len(dataset['train'])} | Test: {len(dataset['test'])}")
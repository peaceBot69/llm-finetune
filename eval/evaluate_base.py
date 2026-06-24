from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from evaluate import load
import torch
import json

rouge = load("rouge")

# Generate response from current model
def generate_response(model, tokenizer, instruction, context, max_new_tokens=100):
    prompt = f"### Instruction:\n{instruction}\n\n### Context:\n{context}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response

# Run on test set (first 50 samples for speed)
test_sample = dataset["test"].select(range(50))

predictions = []
references = []

for sample in test_sample:
    pred = generate_response(model, tokenizer, sample["instruction"], sample["context"])
    predictions.append(pred)
    references.append(sample["response"])

base_scores = rouge.compute(predictions=predictions, references=references)
print("BASE ROUGE:", base_scores)
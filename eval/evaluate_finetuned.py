from peft import PeftModel

# Load base fresh + attach adapter
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
ft_model = PeftModel.from_pretrained(base_model, "./models/lora_adapter")
ft_model.eval()

# Run same test set
ft_predictions = []

for sample in test_sample:
    pred = generate_response(ft_model, tokenizer, sample["instruction"], sample["context"])
    ft_predictions.append(pred)

ft_scores = rouge.compute(predictions=ft_predictions, references=references)
print("FINETUNED ROUGE:", ft_scores)
import pandas as pd

results = {
    "metric": ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
    "base": [base_scores["rouge1"], base_scores["rouge2"], base_scores["rougeL"]],
    "finetuned": [ft_scores["rouge1"], ft_scores["rouge2"], ft_scores["rougeL"]],
}

df = pd.DataFrame(results)
df["improvement"] = ((df["finetuned"] - df["base"]) / df["base"] * 100).round(1)
df = df.round(4)
print(df.to_string(index=False))
df.to_csv("benchmark_results.csv", index=False)
print("\nSaved to benchmark_results.csv")
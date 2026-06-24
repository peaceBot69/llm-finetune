# Domain-Adaptive LLM Fine-Tuning & Evaluation Pipeline

Fine-tuning `Qwen2-0.5B` on a domain QA dataset using QLoRA (4-bit quantization) + LoRA adapters, with rigorous base vs fine-tuned benchmarking using ROUGE metrics.

---

## Results

| Metric | Base Model | Fine-Tuned | Improvement |
|--------|-----------|------------|-------------|
| ROUGE-1 | 0.0077 | 0.3429 | **43x** |
| ROUGE-2 | 0.0000 | 0.2047 | — |
| ROUGE-L | 0.0077 | 0.3040 | **39x** |

Evaluated on 50-sample held-out test set from `databricks/databricks-dolly-15k`.

---

## Stack

- `transformers` — model loading (Qwen2-0.5B)
- `peft` — LoRA adapter attachment
- `trl` — SFTTrainer for instruction fine-tuning
- `bitsandbytes` — 4-bit QLoRA quantization
- `datasets` — HuggingFace dataset loading
- `evaluate` — ROUGE metric computation

---

## Dataset

**`databricks/databricks-dolly-15k`** — 15K human-written instruction-response pairs.

- Filtered: `closed_qa` category only → **1,773 samples**
- Train/Test split: 90/10 → **1,595 train | 178 test**
- Prompt format:
```
### Instruction:
{instruction}

### Context:
{context}

### Response:
{response}
```

---

## Architecture

```
data/prepare_dataset.py       → load, filter, format, train/test split
train/finetune.py             → QLoRA config, LoRA adapters (r=8), SFTTrainer (3 epochs)
eval/evaluate_base.py         → base model inference on test set, ROUGE scores
eval/evaluate_finetuned.py    → fine-tuned model inference, ROUGE scores
eval/compare.py               → delta table, saves benchmark_results.csv
```

---

## LoRA Config

| Parameter | Value |
|-----------|-------|
| Rank (r) | 8 |
| Alpha | 16 |
| Target modules | q_proj, v_proj |
| Dropout | 0.05 |
| Quantization | 4-bit NF4 |
| Trainable params | 540,672 (0.11% of total) |

---

## Training

| Parameter | Value |
|-----------|-------|
| Epochs | 3 |
| Batch size | 4 |
| Gradient accumulation | 2 |
| Learning rate | 2e-4 |
| Precision | bfloat16 |
| Train loss (start) | 2.31 |
| Train loss (end) | 2.15 |

---

## Repo Structure

```
llm-finetune/
├── data/
│   └── prepare_dataset.py
├── train/
│   └── finetune.py
├── eval/
│   ├── evaluate_base.py
│   ├── evaluate_finetuned.py
│   └── compare.py
├── results/
│   └── benchmark_results.csv
├── notebooks/
│   └── exploration.ipynb
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/peaceBot69/llm-finetune.git
cd llm-finetune
pip install -r requirements.txt
```

**Recommended:** Run on GPU (T4 or better). Free Google Colab T4 sufficient.

```bash
python data/prepare_dataset.py
python train/finetune.py
python eval/evaluate_base.py
python eval/evaluate_finetuned.py
python eval/compare.py
```

---

## Key Findings

- Base `Qwen2-0.5B` scores near-zero ROUGE on closed QA — model generates fluent but off-topic text without instruction tuning
- 3 epochs of LoRA fine-tuning on 1.6K samples sufficient for significant domain adaptation
- QLoRA (4-bit) enables fine-tuning on free-tier GPU with <1GB adapter size
- Only 0.11% of parameters trained — base model knowledge preserved

# lora-finetune-walkthrough

Fine-tune DistilBERT on GLUE SST-2 sentiment with a from-scratch LoRA adapter,
reporting before/after validation accuracy, training wall time, and peak GPU
memory, plus a rank sweep that plots the accuracy vs memory tradeoff.

## Problem

Full fine-tuning of a transformer updates every weight, which costs memory
proportional to the whole model and produces a full-size checkpoint per task.
LoRA freezes the pretrained weights and learns a small low-rank update to the
attention query/value projections instead. The question this repo answers
concretely: how much accuracy do you recover on a real task (SST-2) while
training well under 1% of the parameters, and how does the LoRA rank trade
accuracy against trainable-parameter count and GPU memory?

## Approach

- Implement `LoRALinear` from scratch: wrap a frozen `nn.Linear` with a
  trainable low-rank update `y = W x + (alpha/r) * B(A x)`, with `B` zero-init
  so the layer is a no-op at init and reproduces the base output exactly.
- Inject adapters only into the attention `q_lin` and `v_lin` projections of
  DistilBERT, freeze all base weights, and unfreeze the classifier head.
- Train only the LoRA factors plus the head with AdamW; log train loss and
  val accuracy per epoch with tqdm.
- Measure wall time with `time.perf_counter` and peak memory with
  `torch.cuda.max_memory_allocated`.
- Evaluate before (frozen base + random head) vs after (LoRA-tuned).
- Sweep rank in {1, 2, 4, 8, 16, 32}, recording val accuracy, trainable-param
  count, and peak memory, then plot the tradeoff curve.

## Setup

```bash
# create and activate a virtualenv (python 3.12)
uv venv --python 3.12 .venv        # or: python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install torch for RTX 5090 (sm_120) from the CUDA 12.8 wheel index
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

cp .env.example .env               # HF_TOKEN is optional (public model/data)
```

## How to run

```bash
# 1. download and cache SST-2 + the tokenizer
python scripts/00_download_data.py

# 2. train with LoRA (default rank 8) and save outputs/train_result.json
python scripts/01_train.py --rank 8 --epochs 3

# 3. before vs after evaluation (baseline frozen model vs LoRA-tuned)
python scripts/02_eval.py --rank 8 --epochs 3

# 4. sweep the LoRA rank -> outputs/sweep.json and outputs/sweep.png
python scripts/03_sweep_rank.py --ranks 1 2 4 8 16 32

# tests
pytest -q
```

## Results

Measured on an RTX 5090 with DistilBERT-base-uncased on GLUE SST-2, using a
small-scale slice of 2000 train / 500 val examples for one epoch, with
from-scratch LoRA on the attention query/value projections.

At rank 8, the frozen base model (with a random classifier head) scores 0.4000
validation accuracy. After LoRA training, validation accuracy reaches 0.8440,
an accuracy lift of +0.4440, while training only 739,586 parameters, or 1.102%
of the 67.1M total. Peak GPU memory during training is 1200.2 MB.

Rank sweep (one epoch, same data slice):

| rank | val accuracy | trainable params | trainable % | peak memory (MB) |
|-----:|-------------:|-----------------:|------------:|-----------------:|
| 4    | 0.840        | 665,858          | 0.99%       | 1198.7           |
| 8    | 0.844        | 739,586          | 1.10%       | 1200.2           |
| 16   | 0.834        | 887,042          | 1.32%       | 1468.1           |

LoRA lifts validation accuracy from 0.40 to about 0.84 while training only
about 1% of the parameters. On this small-scale one-epoch run, accuracy is
already saturated by rank 4, so higher rank does not help here, while peak
memory grows with rank (1199 MB at rank 4 up to 1468 MB at rank 16). Read
these as a small-scale RTX 5090 benchmark rather than a converged result.

![Rank sweep: validation accuracy and peak GPU memory vs rank](docs/sweep.png)

The sweep plot (`docs/sweep.png`) overlays validation accuracy and peak GPU
memory against rank on a shared x-axis so the tradeoff point is easy to read.

## What I'd do next at larger scale

Move to a larger backbone (RoBERTa-large or a small causal LM) and the full
SST-2 train split, and adapt more projection types (key/output and the MLP)
to see how the rank/accuracy curve shifts. Add mixed-precision training and
gradient checkpointing to push memory lower, and compare against full
fine-tuning as an upper bound on accuracy at its full memory cost.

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

Numbers below are produced by running the commands above; this repo ships the
code, run it to populate them.

Expected qualitative behavior:

- LoRA trains a tiny fraction of the model. With adapters on `q_lin`/`v_lin`
  plus the small classifier head, the trainable share should stay well under 1%
  of the ~66M DistilBERT parameters (the LoRA factors add `2 * r * (in + out)`
  per adapted layer).
- Validation accuracy should rise well above the untuned baseline. The
  baseline uses a randomly initialized classifier head, so its accuracy starts
  near chance (~0.5); after a few epochs of LoRA training it should climb to a
  strong SST-2 accuracy.
- In the rank sweep, accuracy should increase with rank but with diminishing
  returns, while trainable parameters and peak memory grow roughly linearly in
  rank. That gives a good tradeoff point at a modest rank (often around 4-8),
  past which extra rank buys little accuracy for more memory.

| rank | val accuracy | trainable params | peak memory (MB) |
|-----:|-------------:|-----------------:|-----------------:|
| 1    | TBD (run)    | TBD (run)        | TBD (run)        |
| 2    | TBD (run)    | TBD (run)        | TBD (run)        |
| 4    | TBD (run)    | TBD (run)        | TBD (run)        |
| 8    | TBD (run)    | TBD (run)        | TBD (run)        |
| 16   | TBD (run)    | TBD (run)        | TBD (run)        |
| 32   | TBD (run)    | TBD (run)        | TBD (run)        |

The sweep plot (`outputs/sweep.png`) overlays validation accuracy and peak GPU
memory against rank on a shared x-axis so the tradeoff point is easy to read.

## What I'd do next at larger scale

Move to a larger backbone (RoBERTa-large or a small causal LM) and the full
SST-2 train split, and adapt more projection types (key/output and the MLP)
to see how the rank/accuracy curve shifts. Add mixed-precision training and
gradient checkpointing to push memory lower, and compare against full
fine-tuning as an upper bound on accuracy at its full memory cost.

"""Evaluation helpers: accuracy on the SST-2 validation split."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def evaluate_accuracy(model, loader: DataLoader, device: torch.device) -> float:
    """Return classification accuracy of ``model`` over ``loader``."""
    model.eval()
    correct = 0
    total = 0
    for batch in tqdm(loader, desc="eval", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / max(total, 1)


def load_base_model(model_name: str, num_labels: int = 2):
    """Load a fresh sequence-classification model (random classifier head)."""
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

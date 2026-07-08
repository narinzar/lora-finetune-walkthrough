"""Load and tokenize the GLUE SST-2 sentiment subset for DistilBERT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 128


@dataclass
class DataConfig:
    model_name: str = DEFAULT_MODEL
    train_size: int = 3000
    val_size: int = 500
    max_length: int = MAX_LENGTH
    batch_size: int = 32
    seed: int = 42


class SST2Dataset(Dataset):
    """Holds already-tokenized SST-2 examples as tensors."""

    def __init__(self, encodings: Dict[str, torch.Tensor], labels: torch.Tensor):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_tokenizer(model_name: str = DEFAULT_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def _tokenize(tokenizer, sentences, max_length: int) -> Dict[str, torch.Tensor]:
    enc = tokenizer(
        list(sentences),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def build_datasets(config: DataConfig):
    """Load SST-2, take small train/val slices, and tokenize them.

    Returns (train_dataset, val_dataset).
    """
    from datasets import load_dataset

    raw = load_dataset("nyu-mll/glue", "sst2")
    train_raw = raw["train"].shuffle(seed=config.seed).select(
        range(min(config.train_size, len(raw["train"])))
    )
    # SST-2 test labels are hidden (-1); use the validation split for eval.
    val_raw = raw["validation"].select(
        range(min(config.val_size, len(raw["validation"])))
    )

    tokenizer = load_tokenizer(config.model_name)

    train_enc = _tokenize(tokenizer, train_raw["sentence"], config.max_length)
    val_enc = _tokenize(tokenizer, val_raw["sentence"], config.max_length)

    train_labels = torch.tensor(train_raw["label"], dtype=torch.long)
    val_labels = torch.tensor(val_raw["label"], dtype=torch.long)

    train_ds = SST2Dataset(train_enc, train_labels)
    val_ds = SST2Dataset(val_enc, val_labels)
    return train_ds, val_ds


def build_dataloaders(config: DataConfig):
    """Return (train_loader, val_loader) built from small SST-2 slices."""
    train_ds, val_ds = build_datasets(config)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader

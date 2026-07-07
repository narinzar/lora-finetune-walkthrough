"""Tests for SST-2 loading and tokenization.

These require network access to fetch the dataset and tokenizer. If either is
unavailable, the tests skip rather than fail.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import DataConfig, build_datasets  # noqa: E402


def _try_build(train_size, val_size, max_length):
    cfg = DataConfig(
        train_size=train_size,
        val_size=val_size,
        max_length=max_length,
        batch_size=8,
    )
    try:
        return build_datasets(cfg)
    except Exception as exc:  # network/offline or missing deps
        pytest.skip(f"datasets/tokenizer unavailable: {exc}")


def test_tokenization_shapes_and_labels():
    max_length = 64
    train_ds, val_ds = _try_build(train_size=20, val_size=10, max_length=max_length)

    assert len(train_ds) == 20
    assert len(val_ds) == 10

    item = train_ds[0]
    assert item["input_ids"].shape == (max_length,)
    assert item["attention_mask"].shape == (max_length,)
    assert item["input_ids"].dtype == torch.long
    assert item["attention_mask"].dtype in (torch.long, torch.int64)

    # Label is a scalar long tensor in {0, 1}.
    label = item["labels"]
    assert label.dtype == torch.long
    assert int(label.item()) in (0, 1)


def test_all_labels_binary():
    train_ds, _ = _try_build(train_size=32, val_size=8, max_length=32)
    labels = set(int(train_ds[i]["labels"].item()) for i in range(len(train_ds)))
    assert labels.issubset({0, 1})


def test_attention_mask_is_binary():
    train_ds, _ = _try_build(train_size=8, val_size=4, max_length=32)
    mask = train_ds[0]["attention_mask"]
    unique = set(int(v) for v in mask.tolist())
    assert unique.issubset({0, 1})

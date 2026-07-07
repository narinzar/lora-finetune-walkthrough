"""Sweep the LoRA rank and record the accuracy vs memory tradeoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .train import TrainConfig, result_to_dict, train_lora


DEFAULT_RANKS = (1, 2, 4, 8, 16, 32)


@dataclass
class SweepConfig:
    model_name: str = "distilbert-base-uncased"
    ranks: tuple = DEFAULT_RANKS
    alpha: float = 16.0
    lr: float = 5e-4
    epochs: int = 2
    train_size: int = 2000
    val_size: int = 500
    batch_size: int = 32
    seed: int = 42


def run_sweep(config: SweepConfig, device: Optional[torch.device] = None) -> List[Dict]:
    """Train one short run per rank and collect the per-rank metrics."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records: List[Dict] = []
    for rank in config.ranks:
        train_cfg = TrainConfig(
            model_name=config.model_name,
            rank=rank,
            alpha=config.alpha,
            lr=config.lr,
            epochs=config.epochs,
            train_size=config.train_size,
            val_size=config.val_size,
            batch_size=config.batch_size,
            seed=config.seed,
        )
        print(f"=== sweeping rank {rank} ===")
        result = train_lora(train_cfg, device=device, verbose=True)
        records.append(result_to_dict(result))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return records


def plot_sweep(records: List[Dict], out_path: str) -> None:
    """Plot accuracy-vs-rank and memory-vs-rank on a shared figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = [r["rank"] for r in records]
    accs = [r["final_val_acc"] for r in records]
    mems = [r["peak_memory_mb"] for r in records]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_acc = "tab:blue"
    ax1.set_xlabel("LoRA rank r")
    ax1.set_ylabel("Validation accuracy", color=color_acc)
    ax1.plot(ranks, accs, "o-", color=color_acc, label="val accuracy")
    ax1.tick_params(axis="y", labelcolor=color_acc)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ranks)
    ax1.set_xticklabels([str(r) for r in ranks])

    ax2 = ax1.twinx()
    color_mem = "tab:red"
    ax2.set_ylabel("Peak GPU memory (MB)", color=color_mem)
    ax2.plot(ranks, mems, "s--", color=color_mem, label="peak memory")
    ax2.tick_params(axis="y", labelcolor=color_mem)

    plt.title("LoRA rank: accuracy vs peak memory tradeoff")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

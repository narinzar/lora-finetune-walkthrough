"""Training loop over LoRA (plus classifier) parameters for SST-2."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import DataConfig, build_dataloaders
from .eval import evaluate_accuracy, load_base_model
from .lora import (
    count_total_parameters,
    count_trainable_parameters,
    inject_lora,
    mark_classifier_trainable,
)


@dataclass
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    rank: int = 8
    alpha: float = 16.0
    lr: float = 5e-4
    epochs: int = 3
    train_size: int = 3000
    val_size: int = 500
    batch_size: int = 32
    seed: int = 42


@dataclass
class TrainResult:
    rank: int
    baseline_val_acc: float
    final_val_acc: float
    trainable_params: int
    total_params: int
    trainable_fraction: float
    peak_memory_mb: float
    wall_time_s: float
    val_acc_history: List[float] = field(default_factory=list)


def build_lora_model(config: TrainConfig, device: torch.device):
    """Load the base model, inject LoRA into attention q/v, unfreeze head."""
    model = load_base_model(config.model_name, num_labels=2)
    inject_lora(model, r=config.rank, alpha=config.alpha)
    mark_classifier_trainable(model)
    return model.to(device)


def save_adapter(model: torch.nn.Module, path: str) -> None:
    """Save only the trainable (LoRA + classifier) weights to ``path``.

    This keeps the artifact small: the frozen DistilBERT backbone is not
    stored, only the parameters that received gradients.
    """
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save(state, path)


def train_lora(
    config: TrainConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    save_adapter_path: Optional[str] = None,
) -> TrainResult:
    """Fine-tune with LoRA and return before/after metrics plus cost stats."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(config.seed)

    data_cfg = DataConfig(
        model_name=config.model_name,
        train_size=config.train_size,
        val_size=config.val_size,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    train_loader, val_loader = build_dataloaders(data_cfg)

    model = build_lora_model(config, device)

    trainable = count_trainable_parameters(model)
    total = count_total_parameters(model)

    # Baseline (before): frozen base + random classifier head + zero-init LoRA.
    baseline_acc = evaluate_accuracy(model, val_loader, device)
    if verbose:
        print(f"[rank {config.rank}] baseline val acc: {baseline_acc:.4f}")

    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optim_params, lr=config.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    val_history: List[float] = []
    start = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        pbar = tqdm(
            train_loader,
            desc=f"rank {config.rank} epoch {epoch + 1}/{config.epochs}",
            leave=False,
        )
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        val_acc = evaluate_accuracy(model, val_loader, device)
        val_history.append(val_acc)
        if verbose:
            avg_loss = running / max(len(train_loader), 1)
            print(
                f"[rank {config.rank}] epoch {epoch + 1}: "
                f"train_loss={avg_loss:.4f} val_acc={val_acc:.4f}"
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - start

    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_mem_mb = 0.0

    final_acc = val_history[-1] if val_history else baseline_acc

    if save_adapter_path is not None:
        save_adapter(model, save_adapter_path)
        if verbose:
            print(f"[rank {config.rank}] saved adapter weights to {save_adapter_path}")

    return TrainResult(
        rank=config.rank,
        baseline_val_acc=baseline_acc,
        final_val_acc=final_acc,
        trainable_params=trainable,
        total_params=total,
        trainable_fraction=trainable / max(total, 1),
        peak_memory_mb=peak_mem_mb,
        wall_time_s=wall_time,
        val_acc_history=val_history,
    )


def result_to_dict(result: TrainResult) -> Dict:
    return {
        "rank": result.rank,
        "baseline_val_acc": result.baseline_val_acc,
        "final_val_acc": result.final_val_acc,
        "trainable_params": result.trainable_params,
        "total_params": result.total_params,
        "trainable_fraction": result.trainable_fraction,
        "peak_memory_mb": result.peak_memory_mb,
        "wall_time_s": result.wall_time_s,
        "val_acc_history": result.val_acc_history,
    }

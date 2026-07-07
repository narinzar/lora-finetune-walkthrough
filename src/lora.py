"""From-scratch LoRA adapter for nn.Linear layers.

A LoRA layer wraps a frozen base linear map W and adds a trainable low-rank
update:

    y = W x + (alpha / r) * (B (A x))

where A has shape (r, in_features) and B has shape (out_features, r). B is
initialized to zero so that at the start of training the adapter is a no-op and
the wrapped layer reproduces the base linear output exactly. Only A and B carry
gradients; the base weight and bias stay frozen.

This module is written from scratch and does not depend on peft.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear with a trainable low-rank A@B update.

    Parameters
    ----------
    base: the nn.Linear to wrap. Its weight/bias are frozen in place.
    r: LoRA rank. Must be >= 1.
    alpha: LoRA scaling numerator. The update is scaled by alpha / r.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r

        # Freeze the wrapped base linear (weight and bias if present).
        for p in self.base.parameters():
            p.requires_grad_(False)

        # Trainable low-rank factors.
        # A: (r, in_features), B: (out_features, r).
        self.lora_a = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, r))

        # Kaiming-style init for A; B stays zero so init output == base output.
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # (x @ A^T) @ B^T, keeping the low-rank bottleneck explicit.
        lora_out = (x @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + self.scaling * lora_out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}"
        )


def _get_module(root: nn.Module, dotted_name: str) -> nn.Module:
    module = root
    for part in dotted_name.split("."):
        module = getattr(module, part)
    return module


def _set_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def inject_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    target_suffixes: tuple = ("q_lin", "v_lin"),
) -> List[str]:
    """Replace attention query/value projections with LoRALinear wrappers.

    Walks the model, and for every nn.Linear whose attribute path ends with one
    of ``target_suffixes`` (DistilBERT uses ``q_lin`` and ``v_lin`` for the
    attention query and value projections), swaps it for a LoRALinear wrapping
    the original layer. All non-LoRA parameters in the model are then frozen.

    Returns the list of module paths that were wrapped.
    """
    # Collect targets first; do not mutate while iterating named_modules().
    to_wrap: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.split(".")[-1] in target_suffixes:
            to_wrap.append(name)

    for name in to_wrap:
        base_linear = _get_module(model, name)
        wrapped = LoRALinear(base_linear, r=r, alpha=alpha)
        _set_module(model, name, wrapped)

    # Freeze everything, then re-enable only the LoRA factors.
    for p in model.parameters():
        p.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.requires_grad_(True)
            module.lora_b.requires_grad_(True)

    return to_wrap


def mark_classifier_trainable(model: nn.Module) -> List[str]:
    """Unfreeze the classification head so it can learn the task.

    The base transformer stays frozen; only LoRA factors and the classifier
    (pre_classifier + classifier for DistilBERT) receive gradients. Returns the
    names of parameters that were unfrozen here.
    """
    unfrozen: List[str] = []
    for name, param in model.named_parameters():
        if "classifier" in name:
            param.requires_grad_(True)
            unfrozen.append(name)
    return unfrozen


def lora_trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return the list of parameters that currently require gradients."""
    return [p for p in model.parameters() if p.requires_grad]


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters with requires_grad == True."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    """Count all parameters in the model."""
    return sum(p.numel() for p in model.parameters())

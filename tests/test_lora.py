"""Tests for the from-scratch LoRA adapter."""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lora import (  # noqa: E402
    LoRALinear,
    count_trainable_parameters,
    inject_lora,
)


def test_zero_init_matches_base_output():
    """With B == 0 at init, the wrapped layer equals the base linear exactly."""
    torch.manual_seed(0)
    base = nn.Linear(16, 8)
    lora = LoRALinear(base, r=4, alpha=8.0)

    x = torch.randn(5, 16)
    base_out = base(x)
    lora_out = lora(x)

    assert torch.allclose(base_out, lora_out, atol=1e-6)


def test_nonzero_after_training_step():
    """Once B is nudged away from zero, the output diverges from the base."""
    torch.manual_seed(0)
    base = nn.Linear(16, 8)
    lora = LoRALinear(base, r=4, alpha=8.0)

    with torch.no_grad():
        lora.lora_b.add_(0.1)

    x = torch.randn(5, 16)
    assert not torch.allclose(base(x), lora(x), atol=1e-6)


def test_output_shape():
    base = nn.Linear(32, 12)
    lora = LoRALinear(base, r=8, alpha=16.0)
    x = torch.randn(7, 3, 32)
    out = lora(x)
    assert out.shape == (7, 3, 12)


def test_trainable_param_count_per_adapter():
    """Trainable LoRA params equal r*(in+out) = |A| + |B| per adapter."""
    in_f, out_f, r = 16, 8, 4
    base = nn.Linear(in_f, out_f)
    lora = LoRALinear(base, r=r, alpha=8.0)

    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert trainable == r * (in_f + out_f)


def test_base_weights_frozen():
    base = nn.Linear(16, 8)
    lora = LoRALinear(base, r=4, alpha=8.0)
    assert lora.base.weight.requires_grad is False
    if lora.base.bias is not None:
        assert lora.base.bias.requires_grad is False
    assert lora.lora_a.requires_grad is True
    assert lora.lora_b.requires_grad is True


def test_inject_lora_into_toy_model_freezes_base_and_counts():
    """Injecting into two q/v-style projections yields 2*r*(in+out) trainable."""

    class Attn(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.q_lin = nn.Linear(d, d)
            self.k_lin = nn.Linear(d, d)
            self.v_lin = nn.Linear(d, d)

        def forward(self, x):
            return self.q_lin(x) + self.k_lin(x) + self.v_lin(x)

    class Toy(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.attn = Attn(d)

        def forward(self, x):
            return self.attn(x)

    d = 16
    model = Toy(d)
    wrapped = inject_lora(model, r=4, alpha=8.0, target_suffixes=("q_lin", "v_lin"))

    # Two layers wrapped: q_lin and v_lin, but not k_lin.
    assert set(wrapped) == {"attn.q_lin", "attn.v_lin"}

    # Trainable params: 2 adapters * r * (in + out).
    expected = 2 * 4 * (d + d)
    assert count_trainable_parameters(model) == expected

    # k_lin remains a plain frozen linear.
    assert isinstance(model.attn.k_lin, nn.Linear)
    assert model.attn.k_lin.weight.requires_grad is False

    # q_lin and v_lin are now LoRALinear wrappers.
    assert isinstance(model.attn.q_lin, LoRALinear)
    assert isinstance(model.attn.v_lin, LoRALinear)


def test_rank_below_one_raises():
    base = nn.Linear(8, 8)
    try:
        LoRALinear(base, r=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for r < 1")

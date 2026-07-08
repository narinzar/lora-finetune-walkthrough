"""Train DistilBERT on SST-2 with LoRA and print before/after metrics.

Saves the run metrics to outputs/train_result.json.
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import TrainConfig, result_to_dict, train_lora  # noqa: E402

OUTPUTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SST-2 with LoRA.")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--train-size", type=int, default=3000)
    p.add_argument("--val-size", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    config = TrainConfig(
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        epochs=args.epochs,
        train_size=args.train_size,
        val_size=args.val_size,
        batch_size=args.batch_size,
    )

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    adapter_path = os.path.join(OUTPUTS_DIR, "lora_adapter.pt")
    result = train_lora(config, save_adapter_path=adapter_path)

    print("\n=== summary ===")
    print(f"rank:                {result.rank}")
    print(f"trainable params:    {result.trainable_params:,}")
    print(f"total params:        {result.total_params:,}")
    print(f"trainable fraction:  {result.trainable_fraction * 100:.3f}%")
    print(f"baseline val acc:    {result.baseline_val_acc:.4f}")
    print(f"final val acc:       {result.final_val_acc:.4f}")
    print(f"peak GPU memory MB:  {result.peak_memory_mb:.1f}")
    print(f"wall time seconds:   {result.wall_time_s:.1f}")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUTS_DIR, "train_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result_to_dict(result), f, indent=2)
    print(f"\nsaved metrics to {out_path}")


if __name__ == "__main__":
    main()

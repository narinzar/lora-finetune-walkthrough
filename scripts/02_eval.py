"""Compare frozen-base (before) vs LoRA-tuned (after) validation accuracy.

This trains a short LoRA run and reports the baseline accuracy of the untuned
model (frozen base + random classifier head) against the tuned accuracy.
"""

import argparse
import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import TrainConfig, train_lora  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Before/after LoRA evaluation.")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--train-size", type=int, default=3000)
    p.add_argument("--val-size", type=int, default=500)
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    config = TrainConfig(
        rank=args.rank,
        epochs=args.epochs,
        train_size=args.train_size,
        val_size=args.val_size,
    )

    result = train_lora(config)

    lift = result.final_val_acc - result.baseline_val_acc
    print("\n=== before vs after ===")
    print(f"before (frozen base, untuned): {result.baseline_val_acc:.4f}")
    print(f"after  (LoRA-tuned):           {result.final_val_acc:.4f}")
    print(f"accuracy lift:                 {lift:+.4f}")
    print(
        f"trainable fraction:            "
        f"{result.trainable_fraction * 100:.3f}% of all params"
    )


if __name__ == "__main__":
    main()

"""Sweep the LoRA rank and save the accuracy vs memory tradeoff.

Writes outputs/sweep.json and outputs/sweep.png (accuracy-vs-rank and
memory-vs-rank on a shared figure).
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sweep import SweepConfig, plot_sweep, run_sweep  # noqa: E402

OUTPUTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep LoRA rank.")
    p.add_argument(
        "--ranks",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
        help="LoRA ranks to sweep.",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-size", type=int, default=2000)
    p.add_argument("--val-size", type=int, default=500)
    return p.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    config = SweepConfig(
        ranks=tuple(args.ranks),
        epochs=args.epochs,
        train_size=args.train_size,
        val_size=args.val_size,
    )

    records = run_sweep(config)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    json_path = os.path.join(OUTPUTS_DIR, "sweep.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"\nsaved sweep metrics to {json_path}")

    png_path = os.path.join(OUTPUTS_DIR, "sweep.png")
    plot_sweep(records, png_path)
    print(f"saved tradeoff plot to {png_path}")

    print("\n=== rank / accuracy / params / memory ===")
    print(f"{'rank':>5} {'val_acc':>9} {'trainable':>12} {'peak_MB':>10}")
    for r in records:
        print(
            f"{r['rank']:>5} {r['final_val_acc']:>9.4f} "
            f"{r['trainable_params']:>12,} {r['peak_memory_mb']:>10.1f}"
        )


if __name__ == "__main__":
    main()

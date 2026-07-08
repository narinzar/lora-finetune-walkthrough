"""Download and cache the GLUE SST-2 dataset and the DistilBERT tokenizer.

Run this once before training so later scripts do not block on downloads.
"""

import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import DEFAULT_MODEL, load_tokenizer  # noqa: E402


def main() -> None:
    load_dotenv()
    from datasets import load_dataset

    print("Downloading GLUE SST-2 ...")
    raw = load_dataset("nyu-mll/glue", "sst2")
    print(
        f"  train={len(raw['train'])} "
        f"validation={len(raw['validation'])} "
        f"test={len(raw['test'])}"
    )

    print(f"Downloading tokenizer for {DEFAULT_MODEL} ...")
    tok = load_tokenizer(DEFAULT_MODEL)
    sample = tok("a small but heartfelt film", truncation=True)
    print(f"  sample input_ids length: {len(sample['input_ids'])}")
    print("Done. Data and tokenizer are cached.")


if __name__ == "__main__":
    main()

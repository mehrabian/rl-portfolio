"""Prepare GSM8K for GRPO: chat prompts + gold answer column."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

_cfg = importlib.import_module("00-config")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GSM8K for GRPO")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Override MAX_TRAIN_SAMPLES (use for smoke)",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Override MAX_EVAL_SAMPLES",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use SMOKE_MAX_TRAIN_SAMPLES from config",
    )
    return parser.parse_args()


def build_prompt(question: str) -> list[dict[str, str]]:
    if not question:
        raise ValueError("Empty GSM8K question")
    user_content = _cfg.PROMPT_TEMPLATE.format(question=question)
    return [
        {"role": "system", "content": _cfg.SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def prepare_split(split_name: str, max_samples: int | None) -> object:
    from datasets import load_dataset

    ds = load_dataset(_cfg.DATASET_NAME, _cfg.DATASET_CONFIG, split=split_name)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError(f"max_samples must be > 0, got {max_samples}")
        n = min(int(max_samples), len(ds))
        ds = ds.select(range(n))

    def _map_row(row: dict) -> dict:
        return {
            "prompt": build_prompt(row["question"]),
            "answer": row["answer"],  # full gold solution with #### marker
            "question": row["question"],
        }

    mapped = ds.map(_map_row, remove_columns=ds.column_names)
    return mapped


def main() -> None:
    args = _parse_args()
    _cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)

    max_train = args.max_train_samples
    if args.smoke:
        max_train = _cfg.SMOKE_MAX_TRAIN_SAMPLES
    if max_train is None:
        max_train = _cfg.MAX_TRAIN_SAMPLES

    max_eval = args.max_eval_samples
    if max_eval is None:
        max_eval = _cfg.MAX_EVAL_SAMPLES

    train_ds = prepare_split(_cfg.DATASET_SPLIT_TRAIN, max_train)
    test_ds = prepare_split(_cfg.DATASET_SPLIT_TEST, max_eval)

    train_path = _cfg.DATA_DIR / "gsm8k_train"
    test_path = _cfg.DATA_DIR / "gsm8k_test"
    train_ds.save_to_disk(str(train_path))
    test_ds.save_to_disk(str(test_path))

    meta = {
        "dataset": _cfg.DATASET_NAME,
        "config": _cfg.DATASET_CONFIG,
        "model_name": _cfg.MODEL_NAME,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "system_prompt": _cfg.SYSTEM_PROMPT,
    }
    meta_path = _cfg.DATA_DIR / "prepare_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    print(f"Saved train -> {train_path}")
    print(f"Saved test  -> {test_path}")


if __name__ == "__main__":
    main()

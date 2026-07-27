"""Train Qwen with GRPO on GSM8K using verifiable (exact-match) rewards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

_cfg = importlib.import_module("00-config")
from reward_functions import get_reward_funcs  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO GSM8K trainer")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny run to verify the training loop (few steps, few gens)",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max training steps (useful for short runs)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override checkpoint output directory",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    import torch
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    if _cfg.DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "DEVICE=cuda but torch.cuda.is_available() is False. "
            "Fix CUDA before GRPO training."
        )

    seed = int(args.seed)
    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _cfg.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = _cfg.DATA_DIR / "gsm8k_train"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Prepared train data missing: {train_path}. "
            "Run prepare_data.py first."
        )
    train_dataset = load_from_disk(str(train_path))

    num_generations = _cfg.NUM_GENERATIONS
    max_steps = args.max_steps
    max_completion_length = _cfg.MAX_COMPLETION_LENGTH
    if args.smoke:
        num_generations = _cfg.SMOKE_NUM_GENERATIONS
        max_completion_length = min(max_completion_length, 256)
        if max_steps is None:
            max_steps = _cfg.SMOKE_MAX_STEPS
        print(
            f"[SMOKE] num_generations={num_generations} max_steps={max_steps} "
            f"max_completion_length={max_completion_length} n_train={len(train_dataset)}"
        )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else _cfg.CHECKPOINTS_DIR / f"grpo__seed{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    report_to = ["wandb"] if args.wandb else []

    tokenizer = AutoTokenizer.from_pretrained(
        _cfg.MODEL_NAME,
        revision=_cfg.MODEL_REVISION,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    grpo_kwargs: dict = {
        "output_dir": str(output_dir),
        "run_name": f"grpo-gsm8k-seed{seed}",
        "learning_rate": _cfg.LEARNING_RATE,
        "per_device_train_batch_size": _cfg.PER_DEVICE_TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": _cfg.GRADIENT_ACCUMULATION_STEPS,
        "num_generations": num_generations,
        "max_prompt_length": _cfg.MAX_PROMPT_LENGTH,
        "max_completion_length": max_completion_length,
        "num_train_epochs": _cfg.NUM_TRAIN_EPOCHS,
        "logging_steps": _cfg.LOGGING_STEPS,
        "save_steps": _cfg.SAVE_STEPS,
        "bf16": _cfg.BF16,
        "beta": _cfg.BETA,
        "temperature": _cfg.TEMPERATURE,
        "warmup_ratio": _cfg.WARMUP_RATIO,
        "max_grad_norm": _cfg.MAX_GRAD_NORM,
        "seed": seed,
        "report_to": report_to,
        "remove_unused_columns": False,
        "log_completions": True,
        "gradient_checkpointing": bool(_cfg.GRADIENT_CHECKPOINTING),
    }
    if max_steps is not None:
        grpo_kwargs["max_steps"] = int(max_steps)
    if _cfg.USE_VLLM:
        grpo_kwargs["use_vllm"] = True
        grpo_kwargs["vllm_gpu_memory_utilization"] = _cfg.VLLM_GPU_MEMORY_UTILIZATION

    training_args = GRPOConfig(**grpo_kwargs)
    reward_funcs = get_reward_funcs()

    peft_config = None
    if _cfg.USE_LORA:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=_cfg.LORA_R,
            lora_alpha=_cfg.LORA_ALPHA,
            lora_dropout=_cfg.LORA_DROPOUT,
            target_modules=list(_cfg.LORA_TARGET_MODULES),
            task_type="CAUSAL_LM",
        )

    trainer_kwargs: dict = {
        "model": _cfg.MODEL_NAME,
        "reward_funcs": reward_funcs,
        "args": training_args,
        "train_dataset": train_dataset,
        "processing_class": tokenizer,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = GRPOTrainer(**trainer_kwargs)

    print(
        f"[GRPO] model={_cfg.MODEL_NAME} seed={seed} "
        f"n_train={len(train_dataset)} gens={num_generations} "
        f"out={output_dir}"
    )
    train_result = trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))

    metrics = dict(train_result.metrics) if train_result.metrics else {}
    summary = {
        "model_name": _cfg.MODEL_NAME,
        "seed": seed,
        "n_train": len(train_dataset),
        "num_generations": num_generations,
        "output_dir": str(output_dir),
        "smoke": bool(args.smoke),
        "metrics": metrics,
        "beta": _cfg.BETA,
        "learning_rate": _cfg.LEARNING_RATE,
        "reward_funcs": list(_cfg.REWARD_FUNC_NAMES),
    }
    summary_path = _cfg.RESULTS_DIR / f"train_summary__seed{seed}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()

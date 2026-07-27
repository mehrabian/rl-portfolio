"""Evaluate pass@k on GSM8K for a GRPO (or base) checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

_cfg = importlib.import_module("00-config")
from reward_functions import extract_answer, extract_gold_answer  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GSM8K pass@k evaluation")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model id or local checkpoint path",
    )
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Label for output files (e.g. base, seed1_final)",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=_cfg.PASS_AT_K,
        help="pass@k values to compute",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit eval set size",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0 for k=1, 0.8 otherwise)",
    )
    return parser.parse_args()


def _build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _cfg.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _cfg.PROMPT_TEMPLATE.format(question=question),
        },
    ]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al.)."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def main() -> None:
    args = _parse_args()

    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if _cfg.DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda but CUDA unavailable")

    test_path = _cfg.DATA_DIR / "gsm8k_test"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Prepared test data missing: {test_path}. Run prepare_data.py first."
        )
    ds = load_from_disk(str(test_path))
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("max_samples must be > 0")
        ds = ds.select(range(min(args.max_samples, len(ds))))

    max_k = max(args.k)
    temperature = args.temperature
    if temperature is None:
        temperature = 0.0 if max_k == 1 else float(_cfg.TEMPERATURE)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if _cfg.BF16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    per_problem: list[dict] = []
    n_correct_at_1 = 0

    print(
        f"[EVAL] model={args.model} n={len(ds)} k={args.k} "
        f"temp={temperature} tag={args.tag}"
    )

    for idx, row in enumerate(ds):
        gold = extract_gold_answer(row["answer"])
        messages = _build_messages(row["question"])
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        do_sample = temperature > 0.0
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=_cfg.MAX_COMPLETION_LENGTH,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                num_return_sequences=max_k,
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        preds: list[str | None] = []
        texts: list[str] = []
        for seq in outputs:
            gen = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            texts.append(gen)
            preds.append(extract_answer(gen))

        correct_flags = [p == gold for p in preds]
        c = int(sum(correct_flags))
        if correct_flags[0]:
            n_correct_at_1 += 1

        entry = {
            "idx": idx,
            "gold": gold,
            "preds": preds,
            "n_correct": c,
            "pass_at": {str(k): pass_at_k(max_k, c, k) for k in args.k},
            "completion_0": texts[0][:500],
        }
        per_problem.append(entry)

        if (idx + 1) % 50 == 0 or idx == 0:
            running_p1 = n_correct_at_1 / (idx + 1)
            print(f"  [{idx+1}/{len(ds)}] running pass@1={running_p1:.3f}")

    mean_pass = {
        str(k): float(np.mean([p["pass_at"][str(k)] for p in per_problem]))
        for k in args.k
    }
    summary = {
        "model": args.model,
        "tag": args.tag,
        "n_eval": len(ds),
        "temperature": temperature,
        "k": list(args.k),
        "pass_at_k": mean_pass,
        "greedy_or_first_pass_rate": float(n_correct_at_1 / len(ds)),
    }

    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = _cfg.RESULTS_DIR / f"pass_at_k__{args.tag}.json"
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_problem": per_problem}, f, indent=2)

    # Bar chart of pass@k
    fig, ax = plt.subplots(figsize=(7, 5))
    ks = [str(k) for k in args.k]
    vals = [mean_pass[k] for k in ks]
    ax.bar(ks, vals, color="C0", alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k")
    ax.set_title(f"GSM8K pass@k — {args.tag}")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    plot_path = _cfg.RESULTS_DIR / f"pass_at_k__{args.tag}.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # Histogram of n_correct out of max_k
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = [p["n_correct"] for p in per_problem]
    ax.hist(counts, bins=np.arange(-0.5, max_k + 1.5, 1), color="C1", alpha=0.85, edgecolor="white")
    ax.set_xlabel(f"# correct completions out of {max_k}")
    ax.set_ylabel("Problems")
    ax.set_title(f"Correctness distribution — {args.tag}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    hist_path = _cfg.RESULTS_DIR / f"correctness_hist__{args.tag}.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {detail_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {hist_path}")


if __name__ == "__main__":
    main()

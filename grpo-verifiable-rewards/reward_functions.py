"""Verifiable reward functions for GSM8K GRPO training.

No learned reward model — correctness is checked by exact numeric match.
"""

from __future__ import annotations

import re
from typing import Sequence

import importlib

_cfg = importlib.import_module("00-config")

# Match \boxed{...} or a trailing "#### <answer>" (GSM8K gold format).
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_LAST_NUMBER_RE = re.compile(r"([-+]?\d[\d,]*(?:\.\d+)?)")


def normalize_answer(text: str) -> str:
    """Strip commas / whitespace and normalize a numeric answer string."""
    if text is None:
        raise ValueError("normalize_answer received None")
    cleaned = str(text).strip().replace(",", "")
    # Drop trailing period that is not a decimal
    if cleaned.endswith(".") and cleaned.count(".") == 1:
        cleaned = cleaned[:-1]
    return cleaned


def extract_answer(completion: str) -> str | None:
    """Extract the predicted answer from a model completion.

    Preference order:
      1. \\boxed{...}
      2. #### N  (GSM8K gold style)
      3. last number in the string
    Returns None if nothing parseable is found.
    """
    if completion is None:
        raise ValueError("extract_answer received None completion")

    boxed = _BOXED_RE.findall(completion)
    if boxed:
        return normalize_answer(boxed[-1])

    hashed = _HASH_RE.findall(completion)
    if hashed:
        return normalize_answer(hashed[-1])

    numbers = _LAST_NUMBER_RE.findall(completion)
    if numbers:
        return normalize_answer(numbers[-1])
    return None


def extract_gold_answer(answer_field: str) -> str:
    """GSM8K answers end with '#### <number>'."""
    if answer_field is None:
        raise ValueError("extract_gold_answer received None")
    hashed = _HASH_RE.findall(answer_field)
    if not hashed:
        raise ValueError(
            f"GSM8K gold answer missing #### marker: {answer_field[:120]!r}"
        )
    return normalize_answer(hashed[-1])


def _as_completion_text(completion: object) -> str:
    """TRL may pass a string or a chat message list."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        # chat format: [{"role": "...", "content": "..."}, ...]
        parts: list[str] = []
        for msg in completion:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    return str(completion)


def exact_match_reward(
    completions: Sequence[object],
    answer: Sequence[str],
    **kwargs: object,
) -> list[float]:
    """Reward 1.0 if extracted answer matches gold, else 0.0.

    TRL GRPOTrainer passes dataset columns as kwargs; `answer` must be present.
    """
    if answer is None:
        raise KeyError(
            "exact_match_reward requires dataset column 'answer' "
            "(gold GSM8K solution string)"
        )
    if len(completions) != len(answer):
        raise ValueError(
            f"len(completions)={len(completions)} != len(answer)={len(answer)}"
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, answer):
        gold_norm = extract_gold_answer(str(gold))
        pred = extract_answer(_as_completion_text(completion))
        if pred is not None and pred == gold_norm:
            rewards.append(float(_cfg.CORRECT_REWARD))
        else:
            rewards.append(float(_cfg.INCORRECT_REWARD))
    return rewards


def format_reward(
    completions: Sequence[object],
    **kwargs: object,
) -> list[float]:
    """Small bonus for putting the answer in \\boxed{}."""
    rewards: list[float] = []
    for completion in completions:
        text = _as_completion_text(completion)
        if _BOXED_RE.search(text):
            rewards.append(float(_cfg.FORMAT_REWARD))
        else:
            rewards.append(0.0)
    return rewards


REWARD_REGISTRY: dict[str, object] = {
    "exact_match_reward": exact_match_reward,
    "format_reward": format_reward,
}


def get_reward_funcs(names: list[str] | None = None) -> list[object]:
    """Resolve configured reward function names to callables."""
    selected = names if names is not None else list(_cfg.REWARD_FUNC_NAMES)
    funcs: list[object] = []
    for name in selected:
        if name not in REWARD_REGISTRY:
            raise KeyError(
                f"Unknown reward function {name!r}. "
                f"Known: {sorted(REWARD_REGISTRY.keys())}"
            )
        funcs.append(REWARD_REGISTRY[name])
    return funcs

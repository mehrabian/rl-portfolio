"""Unit tests for GSM8K answer extraction and reward functions."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reward_functions import (
    exact_match_reward,
    extract_answer,
    extract_gold_answer,
    format_reward,
    normalize_answer,
)


def test_normalize_and_extract() -> None:
    assert normalize_answer("1,234") == "1234"
    assert extract_gold_answer("reason\n#### 42") == "42"
    assert extract_answer(r"The answer is \boxed{42}") == "42"
    assert extract_answer("blah #### 7") == "7"
    assert extract_answer("final is 99.") == "99"


def test_exact_match_reward() -> None:
    gold = ["steps #### 15", "steps #### 3"]
    comps = [r"reasoning\n\boxed{15}", "wrong answer 9"]
    rewards = exact_match_reward(comps, answer=gold)
    assert rewards == [1.0, 0.0]


def test_format_reward() -> None:
    rewards = format_reward([r"\boxed{1}", "no box"])
    assert rewards == [0.1, 0.0]


if __name__ == "__main__":
    test_normalize_and_extract()
    test_exact_match_reward()
    test_format_reward()
    print("All reward_functions tests passed")

"""Aggregate GRPO train summaries + pass@k into comparison plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

_cfg = importlib.import_module("00-config")


def main() -> None:
    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pass_files = sorted(_cfg.RESULTS_DIR.glob("pass_at_k__*.json"))
    if not pass_files:
        raise FileNotFoundError(
            f"No pass_at_k__*.json under {_cfg.RESULTS_DIR}. Run eval_pass_at_k.py first."
        )

    tags: list[str] = []
    p1: list[float] = []
    for path in pass_files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        summary = data["summary"]
        tag = summary["tag"]
        pass_at = summary["pass_at_k"]
        if "1" not in pass_at:
            raise KeyError(f"{path} missing pass@1 in pass_at_k")
        tags.append(tag)
        p1.append(float(pass_at["1"]))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(tags, p1, color="C0", alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_ylabel("pass@1")
    ax.set_title("GSM8K pass@1 across checkpoints")
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(p1):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = _cfg.RESULTS_DIR / "pass_at_1_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")

    # Histogram of pass@1 values across tags
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(p1, bins=min(10, max(3, len(p1))), color="C1", alpha=0.85, edgecolor="white")
    ax.set_xlabel("pass@1")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of pass@1 across evaluated checkpoints")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_h = _cfg.RESULTS_DIR / "pass_at_1_hist.png"
    fig.savefig(out_h, dpi=150)
    plt.close(fig)
    print(f"Saved {out_h}")

    agg = {
        "tags": tags,
        "pass_at_1": p1,
        "mean_pass_at_1": float(np.mean(p1)),
        "std_pass_at_1": float(np.std(p1)),
    }
    agg_path = _cfg.RESULTS_DIR / "pass_at_k_aggregate.json"
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()

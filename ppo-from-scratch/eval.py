"""Evaluate a saved PPO checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

_cfg = importlib.import_module("00-config")
from ppo import evaluate_checkpoint  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PPO checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-episodes", type=int, default=_cfg.EVAL_EPISODES)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional path to write eval metrics JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    metrics = evaluate_checkpoint(
        str(ckpt),
        n_episodes=args.n_episodes,
        render=args.render,
        device_str=args.device,
    )
    print(json.dumps(metrics, indent=2))

    if args.out_json is not None:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

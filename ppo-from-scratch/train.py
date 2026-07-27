"""Multi-seed PPO runner with optional W&B logging and result aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is on path for `00-config` import
sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

_cfg = importlib.import_module("00-config")
from ppo import TrainResult, train_ppo  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-seed PPO trainer")
    parser.add_argument(
        "--env-id",
        type=str,
        default=_cfg.DEFAULT_ENV_ID,
        choices=sorted(_cfg.ENV_CONFIGS.keys()),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=_cfg.SEEDS,
        help="Seeds to run (default: all 5 from config)",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging (requires WANDB_API_KEY)",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B even if config USE_WANDB=True",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override DEVICE from config (e.g. cuda or cpu)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke mode: 1 seed, reduced timesteps (for CI / quick check)",
    )
    return parser.parse_args()


def _smooth(values: np.ndarray, window: int = 20) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def _align_curves(
    results: list[TrainResult],
    n_bins: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin episodic returns by global step for multi-seed mean+/-std plot."""
    max_step = max(
        (max(r.global_steps_at_episode) if r.global_steps_at_episode else 0)
        for r in results
    )
    if max_step <= 0:
        raise ValueError("No episodic returns recorded across any seed")

    bin_edges = np.linspace(0, max_step, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    per_seed_binned: list[np.ndarray] = []

    for r in results:
        steps = np.asarray(r.global_steps_at_episode, dtype=np.float64)
        rets = np.asarray(r.episodic_returns, dtype=np.float64)
        binned = np.full(n_bins, np.nan)
        for i in range(n_bins):
            mask = (steps >= bin_edges[i]) & (steps < bin_edges[i + 1])
            if mask.any():
                binned[i] = float(np.mean(rets[mask]))
        # Forward-fill NaNs for cleaner curves
        last = np.nan
        for i in range(n_bins):
            if np.isnan(binned[i]):
                binned[i] = last
            else:
                last = binned[i]
        per_seed_binned.append(binned)

    stacked = np.stack(per_seed_binned, axis=0)
    mean = np.nanmean(stacked, axis=0)
    std = np.nanstd(stacked, axis=0)
    return bin_centers, mean, std


def plot_learning_curves(results: list[TrainResult], out_path: Path) -> None:
    env_id = results[0].env_id
    target = float(_cfg.ENV_CONFIGS[env_id]["target_return"])
    centers, mean, std = _align_curves(results)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(centers, mean, color="C0", label=f"PPO mean (n={len(results)} seeds)")
    ax.fill_between(centers, mean - std, mean + std, color="C0", alpha=0.25, label="+/- 1 std")
    ax.axhline(target, color="C3", linestyle="--", label=f"CleanRL target ({target:.0f})")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Episodic return")
    ax.set_title(f"PPO learning curve — {env_id}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved learning curve: {out_path}")


def plot_final_bar(results: list[TrainResult], out_path: Path) -> None:
    env_id = results[0].env_id
    target = float(_cfg.ENV_CONFIGS[env_id]["target_return"])
    seeds = [r.seed for r in results]
    finals = [r.final_mean_return for r in results]
    mean_f = float(np.mean(finals))
    std_f = float(np.std(finals))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([str(s) for s in seeds], finals, color="C0", alpha=0.8, label="seed final mean")
    ax.axhline(mean_f, color="C2", linestyle="-", label=f"mean={mean_f:.1f} +/- {std_f:.1f}")
    ax.axhline(target, color="C3", linestyle="--", label=f"CleanRL target ({target:.0f})")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Final mean episodic return (last 100)")
    ax.set_title(f"PPO final returns — {env_id}")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved final bar chart: {out_path}")


def plot_return_histogram(results: list[TrainResult], out_path: Path) -> None:
    all_returns = np.concatenate([np.asarray(r.episodic_returns) for r in results])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(all_returns, bins=40, color="C0", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Episodic return")
    ax.set_ylabel("Count")
    ax.set_title(f"Episodic return histogram — {results[0].env_id} ({len(results)} seeds)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved return histogram: {out_path}")


def main() -> None:
    args = _parse_args()
    env_id = args.env_id
    seeds = list(args.seeds)
    use_wandb = bool(args.wandb) and not bool(args.no_wandb)

    # Smoke: temporarily reduce timesteps for a quick correctness check
    original_timesteps = None
    if args.smoke:
        original_timesteps = _cfg.ENV_CONFIGS[env_id]["total_timesteps"]
        _cfg.ENV_CONFIGS[env_id]["total_timesteps"] = 20_000
        seeds = seeds[:1]
        print(f"[SMOKE] reduced total_timesteps {original_timesteps} -> 20000, seeds={seeds}")

    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[TrainResult] = []

    for seed in seeds:
        print("=" * 72)
        result = train_ppo(
            env_id=env_id,
            seed=seed,
            use_wandb=use_wandb,
            device_str=args.device,
        )
        results.append(result)

    # Restore config if smoke
    if original_timesteps is not None:
        _cfg.ENV_CONFIGS[env_id]["total_timesteps"] = original_timesteps

    finals = [r.final_mean_return for r in results]
    summary = {
        "env_id": env_id,
        "seeds": seeds,
        "final_returns": finals,
        "mean": float(np.mean(finals)),
        "std": float(np.std(finals)),
        "target_return": float(_cfg.ENV_CONFIGS[env_id]["target_return"]),
        "checkpoints": [r.checkpoint_path for r in results],
        "elapsed_sec": [r.elapsed_sec for r in results],
        "n_episodes": [len(r.episodic_returns) for r in results],
    }

    tag = "smoke" if args.smoke else "full"
    summary_path = _cfg.RESULTS_DIR / f"summary__{env_id}__{tag}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")
    print(
        f"RESULT {env_id}: mean={summary['mean']:.2f} +/- {summary['std']:.2f} "
        f"(target={summary['target_return']:.1f})"
    )

    plot_learning_curves(
        results, _cfg.RESULTS_DIR / f"learning_curve__{env_id}__{tag}.png"
    )
    plot_final_bar(results, _cfg.RESULTS_DIR / f"final_returns__{env_id}__{tag}.png")
    plot_return_histogram(
        results, _cfg.RESULTS_DIR / f"return_hist__{env_id}__{tag}.png"
    )


if __name__ == "__main__":
    main()

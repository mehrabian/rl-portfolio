"""Tunable hyperparameters for PPO-from-scratch.

All knobs live here. Scripts import from this module — no magic numbers in logic.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"

# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
# CartPole target: CleanRL ppo.py reports 490.04 +/- 6.12 avg episodic return
# LunarLander target: ~200+ avg return by 1M steps (Open RL Benchmark)
ENV_CONFIGS: dict[str, dict] = {
    "CartPole-v1": {
        "total_timesteps": 500_000,
        "num_envs": 4,
        "learning_rate": 2.5e-4,
        "num_steps": 128,
        "num_minibatches": 4,
        "update_epochs": 4,
        "ent_coef": 0.01,
        "target_return": 490.0,
        "hidden_size": 64,
        "normalize_obs": False,
    },
    # Gymnasium 1.x: LunarLander-v2 is removed; v3 is the current discrete env.
    # 1M steps required to approach the ~200 target (500k only reached ~55).
    "LunarLander-v3": {
        "total_timesteps": 1_000_000,
        "num_envs": 8,
        "learning_rate": 2.5e-4,
        "num_steps": 128,
        "num_minibatches": 4,
        "update_epochs": 4,
        "ent_coef": 0.01,
        "target_return": 200.0,
        "hidden_size": 128,
        "normalize_obs": True,
    },
}

DEFAULT_ENV_ID: str = "CartPole-v1"

# ---------------------------------------------------------------------------
# PPO algorithm (CleanRL / openai-baselines defaults)
# ---------------------------------------------------------------------------
GAMMA: float = 0.99
GAE_LAMBDA: float = 0.95
CLIP_COEF: float = 0.2
VF_COEF: float = 0.5
MAX_GRAD_NORM: float = 0.5
NORM_ADV: bool = True
CLIP_VLOSS: bool = True
ANNEAL_LR: bool = True
TARGET_KL: float | None = None  # None = disabled early stopping

# Network
HIDDEN_SIZE: int = 64

# ---------------------------------------------------------------------------
# Experiment rigor
# ---------------------------------------------------------------------------
SEEDS: list[int] = [1, 2, 3, 4, 5]
NUM_SEEDS: int = len(SEEDS)
USE_WANDB: bool = True
WANDB_PROJECT: str = "rl-portfolio-ppo"
WANDB_ENTITY: str | None = None  # set explicitly if needed; None = default entity

# Eval
EVAL_EPISODES: int = 20
LOG_INTERVAL_UPDATES: int = 10

# Device
DEVICE: str = "cuda"  # fail if unavailable — set explicitly, no silent CPU fallback

"""Tunable hyperparameters for GRPO with verifiable rewards on GSM8K."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHECKPOINTS_DIR: Path = RESULTS_DIR / "checkpoints"
DATA_DIR: Path = RESULTS_DIR / "data"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# Qwen2.5-0.5B-Instruct: fits RTX 4090 GRPO (policy+ref+rollouts).
# For 1.5B use LoRA or a larger GPU / vLLM disaggregated rollout.
MODEL_NAME: str = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION: str | None = None  # pin a revision string if required
GRADIENT_CHECKPOINTING: bool = True
# Optional LoRA (set True to fit larger base models on 24GB)
USE_LORA: bool = False
LORA_R: int = 16
LORA_ALPHA: int = 32
LORA_DROPOUT: float = 0.05
LORA_TARGET_MODULES: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_NAME: str = "openai/gsm8k"
DATASET_CONFIG: str = "main"
DATASET_SPLIT_TRAIN: str = "train"
DATASET_SPLIT_TEST: str = "test"
# Subsample for faster iteration; None = full split. Full GSM8K train = 7473.
MAX_TRAIN_SAMPLES: int | None = None
MAX_EVAL_SAMPLES: int | None = None  # full test = 1319

# Prompt template — must elicit a final numeric answer in \boxed{}.
SYSTEM_PROMPT: str = (
    "You are a careful math tutor. Solve the problem step by step. "
    "Put the final numeric answer inside \\boxed{}."
)
PROMPT_TEMPLATE: str = "{question}"

# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------
CORRECT_REWARD: float = 1.0
INCORRECT_REWARD: float = 0.0
FORMAT_REWARD: float = 0.1  # bonus for using \boxed{}
# Names of reward functions registered in reward_functions.py
REWARD_FUNC_NAMES: list[str] = ["exact_match_reward", "format_reward"]

# ---------------------------------------------------------------------------
# GRPO / TRL
# ---------------------------------------------------------------------------
NUM_GENERATIONS: int = 4  # plan minimum is 8; 4 fits 24GB for session runs
# Overnight / full protocol: set NUM_GENERATIONS = 8
TEMPERATURE: float = 0.8
MAX_PROMPT_LENGTH: int = 512
MAX_COMPLETION_LENGTH: int = 384
PER_DEVICE_TRAIN_BATCH_SIZE: int = 1
GRADIENT_ACCUMULATION_STEPS: int = 8
LEARNING_RATE: float = 5e-7
BETA: float = 0.04  # KL penalty coefficient
NUM_TRAIN_EPOCHS: float = 1.0
LOGGING_STEPS: int = 10
SAVE_STEPS: int = 100
EVAL_STEPS: int = 100
WARMUP_RATIO: float = 0.03
MAX_GRAD_NORM: float = 1.0
BF16: bool = True
USE_VLLM: bool = False  # set True if a vLLM rollout server is available
VLLM_GPU_MEMORY_UTILIZATION: float = 0.3

# ---------------------------------------------------------------------------
# Experiment rigor
# ---------------------------------------------------------------------------
SEEDS: list[int] = [1, 2, 3]
USE_WANDB: bool = True
WANDB_PROJECT: str = "rl-portfolio-grpo"
WANDB_ENTITY: str | None = None

# Eval
PASS_AT_K: list[int] = [1, 8]
EVAL_TEMPERATURE: float = 0.0  # greedy for pass@1
EVAL_BATCH_SIZE: int = 4

# Device
DEVICE: str = "cuda"

# Smoke / debug
SMOKE_MAX_TRAIN_SAMPLES: int = 32
SMOKE_MAX_STEPS: int = 4
SMOKE_NUM_GENERATIONS: int = 2

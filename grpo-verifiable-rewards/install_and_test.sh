#!/usr/bin/env bash
set -eo pipefail
sed -i 's/\r$//' /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards/run_full.sh || true
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
pip install "trl>=0.14" datasets accelerate
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
python test_reward_functions.py
python - <<'PY'
import trl
from trl import GRPOTrainer, GRPOConfig
print("trl", trl.__version__)
print("GRPO OK")
PY

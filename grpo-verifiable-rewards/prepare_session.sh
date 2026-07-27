#!/usr/bin/env bash
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python test_reward_functions.py
# Small train set for session; full prepare_data.py uses MAX_TRAIN_SAMPLES=None
python prepare_data.py --max-train-samples 512 --max-eval-samples 200
echo "Data prepared"

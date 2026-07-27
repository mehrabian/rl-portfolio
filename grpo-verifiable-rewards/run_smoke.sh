#!/usr/bin/env bash
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
pip install "trl>=0.14" datasets accelerate peft
python test_reward_functions.py
python prepare_data.py --smoke
python -u train_grpo.py --seed 1 --smoke --max-steps 2
echo "GRPO smoke complete"

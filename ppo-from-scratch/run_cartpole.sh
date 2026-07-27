#!/usr/bin/env bash
# Full multi-seed CartPole benchmark (CleanRL target ~490).
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python -u train.py --env-id CartPole-v1 --no-wandb "$@"

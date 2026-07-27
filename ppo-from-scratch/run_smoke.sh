#!/usr/bin/env bash
# Quick correctness check: 1 seed, 20k steps on CartPole.
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python -u train.py --env-id CartPole-v1 --smoke --no-wandb

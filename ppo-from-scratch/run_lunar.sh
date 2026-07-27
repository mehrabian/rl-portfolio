#!/usr/bin/env bash
# Full multi-seed LunarLander-v3 benchmark (target ~200).
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
python -u train.py --env-id LunarLander-v3 --no-wandb "$@"

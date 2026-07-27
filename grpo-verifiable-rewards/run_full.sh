#!/usr/bin/env bash
# Full 3-seed GRPO training + eval (long-running).
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production

python prepare_data.py

# Base-model baseline on a subset (fast signal) then full if desired
python -u eval_pass_at_k.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tag base_subset200 \
  --k 1 \
  --max-samples 200 \
  --temperature 0.0

for seed in 1 2 3; do
  echo "======== GRPO seed ${seed} ========"
  python -u train_grpo.py --seed "${seed}"
  python -u eval_pass_at_k.py \
    --model "results/checkpoints/grpo__seed${seed}/final" \
    --tag "seed${seed}_final" \
    --k 1 8 \
    --max-samples 200
done

python plot_grpo_results.py
echo "Full GRPO suite complete"

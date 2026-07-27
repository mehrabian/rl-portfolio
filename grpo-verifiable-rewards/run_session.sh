#!/usr/bin/env bash
# Session-scale GRPO: 3 seeds, verifiable rewards, measurable pass@1 delta.
# Full protocol (gens=8, full GSM8K, 1 epoch) is train_grpo.py without these overrides.
set -eo pipefail
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh
conda activate train-spectral-model-production
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Base model pass@1 (100 samples) ==="
python -u eval_pass_at_k.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --tag base_n100 \
  --k 1 \
  --max-samples 100 \
  --temperature 0.0

for seed in 1 2 3; do
  echo "======== GRPO seed ${seed} (32 steps, gens from config) ========"
  python -u train_grpo.py --seed "${seed}" --max-steps 32
  python -u eval_pass_at_k.py \
    --model "results/checkpoints/grpo__seed${seed}/final" \
    --tag "seed${seed}_final_n100" \
    --k 1 \
    --max-samples 100 \
    --temperature 0.0
done

python plot_grpo_results.py
echo "Session GRPO suite complete"

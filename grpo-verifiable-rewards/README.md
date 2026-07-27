# GRPO with Verifiable Rewards (GSM8K)

Fine-tune Qwen2.5-1.5B-Instruct with TRL `GRPOTrainer` on GSM8K using
**exact-match verifiable rewards** — no learned reward model.

This is the RLVR (Reinforcement Learning with Verifiable Rewards) setup behind
DeepSeek-R1-style post-training, and the conceptual twin of ERA's
fitness-function-as-reward loop.

## Structure

| File | Role |
|------|------|
| `00-config.py` | Model, GRPO, reward, paths |
| `reward_functions.py` | Exact-match + format rewards |
| `prepare_data.py` | GSM8K → chat prompts |
| `train_grpo.py` | GRPO training entrypoint |
| `eval_pass_at_k.py` | pass@1 / pass@8 evaluation |
| `test_reward_functions.py` | Unit tests for the verifier |
| `results/` | Metrics, plots, checkpoints |

## Reward design

1. **exact_match_reward** — extract `\boxed{N}` / `#### N` / last number; reward 1.0 iff equals gold
2. **format_reward** — +0.1 if `\boxed{}` is present

## Run

Smoke (verifies the loop):

```bash
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
bash run_smoke.sh
```

Full 3-seed training (needs GPU; ~hours per seed on RTX 4090):

```bash
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python prepare_data.py
python -u train_grpo.py --seed 1
python -u eval_pass_at_k.py --model results/checkpoints/grpo__seed1/final --tag seed1_final --k 1 8
```

Base-model baseline before training:

```bash
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python -u eval_pass_at_k.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base --k 1 --max-samples 200
```

### Results

Session protocol (honest scope): Qwen2.5-0.5B-Instruct, GSM8K subset
n_train=512 / n_eval=100, `num_generations=4`, 32 GRPO steps × 3 seeds.
(Full protocol: 1.5B + gens=8 + full GSM8K — see config comments / `run_full.sh`.)

| Checkpoint | pass@1 (n=100) |
|------------|----------------|
| Base (no GRPO) | **0.36** |
| Seed 1 final | **0.39** |
| Seed 2 final | **0.40** |
| Seed 3 final | **0.38** |
| Trained mean | **0.39 ± 0.008** |

Consistent lift over base on all three seeds after a short run. Not a
DeepSeek-scale result — it is a reproducible RLVR loop with multi-seed reporting.

Plots: `results/pass_at_k__*.png`, `pass_at_1_comparison.png`, `pass_at_1_hist.png`.

## ERA isomorphism


| GRPO / RLVR | ERA |
|-------------|-----|
| Policy | PUCT select + LLM mutate |
| Action | Completion / mutated program |
| Verifiable reward | Sandbox `SCORE=` |
| Group advantage | Rank-score normalization |
| No critic | No critic (sandbox is the oracle) |

See `../blog/era-is-already-rlvr.md` for the full writeup.

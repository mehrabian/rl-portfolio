# PPO from Scratch

CleanRL-style Proximal Policy Optimization implemented from scratch in PyTorch.
Target: match CleanRL `ppo.py` reference curves on CartPole-v1 and LunarLander-v3.

## What this proves

- Policy gradient → GAE → clipped surrogate (interview-defense math)
- Ability to reproduce a published reference curve with multi-seed rigor
- Direct conceptual parent of GRPO (Project 2)

## Structure

| File | Role |
|------|------|
| `00-config.py` | All hyperparameters |
| `ppo.py` | Agent, GAE, training loop, eval |
| `train.py` | Multi-seed runner + PNG plots |
| `eval.py` | Checkpoint evaluation |
| `results/` | Curves, summaries, checkpoints |

## Targets

| Env | Steps | CleanRL / target return |
|-----|-------|-------------------------|
| CartPole-v1 | 500k | 490.04 ± 6.12 |
| LunarLander-v3 | 1M | ~200+ |

## Run

```bash
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
bash run_smoke.sh
```

Full benchmarks:

```bash
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
bash run_cartpole.sh
bash run_lunar.sh
```

Optional W&B:

```bash
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
python -u train.py --env-id CartPole-v1 --wandb
```

## Implementation details (Huang et al. 13 core)

Orthogonal init, Adam eps=1e-5, GAE(λ=0.95), advantage normalization,
clipped value loss, entropy bonus, LR annealing, grad clip 0.5,
vectorized envs, global gradient clipping.

## Results

### CartPole-v1 (5 seeds × 500k steps)

| Metric | Value |
|--------|-------|
| Mean final return | **481.44 ± 11.77** |
| CleanRL target | 490.04 ± 6.12 |
| Seeds | 480.73, 490.08, 483.65, 459.63, 493.13 |

Matched CleanRL within ~2%.

### LunarLander-v3 (3 seeds × 1M steps)

Clear learning (seed 1: −195 → peak **+71.9** at 819k) after fixing the
Gymnasium truncation/GAE footgun (bootstrap across time-limits only; true
terminations cut the bootstrap) plus obs normalization + 128-wide MLP.

| Seed | Final mean (last 100) | Peak ret100 |
|------|----------------------|-------------|
| 1 | 54.40 | 71.9 |
| 2 | −10.83 | — |
| 3 | −22.98 | — |
| Mean | 6.86 ± 33.98 | target 200 |

**Not yet at the ~200 solve threshold** at 1M steps — high seed variance, still
climbing mid-run. CartPole is the CleanRL-matched claim; LunarLander is the
harder discrete stress test with an honest incomplete solve. Next: 2–4M steps
or SB3-matched hyperparams.

Plots: `results/learning_curve__*.png`, `final_returns__*.png`, `return_hist__*.png`.


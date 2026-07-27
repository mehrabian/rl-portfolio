# RL Portfolio

Two sequenced RL projects that connect policy-gradient fundamentals to the
current LLM post-training stack, then reframe ERA in RLVR vocabulary.

```
Week 1                     Weeks 2–4                    Week 4
ppo-from-scratch/   -->    grpo-verifiable-rewards/  -->  blog/
(PPO ↔ CleanRL)            (GRPO ↔ GSM8K RLVR)            (ERA bridge)
```

| Project | Claim |
|---------|-------|
| `ppo-from-scratch/` | I understand policy gradients from scratch |
| `grpo-verifiable-rewards/` | I can do current verifiable-reward post-training |
| `blog/` | I've been building verifier-grounded search (ERA) all along |

## Results (session)

| Artifact | Metric |
|----------|--------|
| PPO CartPole-v1 (5 seeds) | **481.44 ± 11.77** (CleanRL target 490.04 ± 6.12) |
| PPO LunarLander-v3 (3×1M) | Learns (−195 → peak +72); not solved to 200 yet |
| GRPO GSM8K pass@1 | Base **0.36** → trained **0.39 ± 0.008** (3 seeds) |
| Blog | `blog/era-is-already-rlvr.md` |

## Environment

```bash
cd /mnt/c/mnt/00-rl-portfolio
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
```

Requires CUDA GPU (developed on RTX 4090).

## CHANGELOG

- What: Initial portfolio scaffold — PPO from scratch + GRPO/GSM8K + ERA-RLVR blog
- Why: Highest-leverage RL pair for AI-for-science / RLVR hiring narrative
- Files: `ppo-from-scratch/*`, `grpo-verifiable-rewards/*`, `blog/*`, this README

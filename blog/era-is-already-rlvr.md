# I Built a Verifier-Grounded Search System Before I Knew the RL Vocabulary for It

*Hadi Mehrabian — RL portfolio writeup (PPO → GRPO → ERA)*

---

## Hook

For the last year I've been running a system called **ERA** (Empirical Research
Assistance): an LLM mutates Python feature-transform code, a sandbox executes
each candidate, and a held-out score (`SCORE=`) decides what survives. Fifty-plus
experiment campaigns later, it discovers spectral transforms that beat hand-tuned
baselines.

I did not call that reinforcement learning. Then I sat down to learn the
post-training stack that produced DeepSeek-R1 — **GRPO with verifiable rewards** —
and the isomorphism was impossible to miss. Same loop. Different dialect.

This post is the bridge: PPO from scratch (so the math is real), GRPO on GSM8K
(so the current idiom is real), and an explicit map from GRPO onto ERA (so the
crown jewel becomes legible to RL hiring teams).

---

## PPO in five minutes

Proximal Policy Optimization (Schulman et al., 2017) is the workhorse on-policy
policy-gradient algorithm. The idea in one sentence: **take the biggest
policy step you can without leaving the trust region**, approximated by a
clipped probability-ratio surrogate instead of a second-order KL constraint.

Core pieces implemented in [`ppo-from-scratch/ppo.py`](../ppo-from-scratch/ppo.py):

1. **Rollouts** in vectorized Gymnasium envs
2. **GAE(λ)** for low-variance advantage estimates
3. **Clipped surrogate** policy loss
4. **Clipped value loss** + entropy bonus
5. The CleanRL / openai-baselines code-level details (orthogonal init, Adam
   `eps=1e-5`, advantage normalization, LR annealing, grad clip)

### Why this project exists

GRPO is a PPO variant. If you cannot discuss the clipped surrogate, GAE, and why
clipping approximates a trust region, an interviewer will find the gap in ten
minutes. Matching CleanRL curves with multi-seed confidence intervals is the
standard "I actually understand this" signal.

### Results (CartPole-v1 / LunarLander-v3)

Target for CartPole-v1: CleanRL `490.04 ± 6.12`.
Plots land in `ppo-from-scratch/results/`.

| Env | Seeds | Mean final return | Std | Target |
|-----|-------|-------------------|-----|--------|
| CartPole-v1 | 5 | **481.44** | **11.77** | 490 |
| LunarLander-v3 | 3 × 1M | **6.86** (peak seed1 **+71.9**) | **33.98** | 200 |

CartPole seeds: 480.73, 490.08, 483.65, 459.63, 493.13 — within ~2% of the CleanRL mean.
LunarLander: learns hard (−195 → +72) after a truncation/GAE fix + obs norm, but
does not yet solve to 200 at 1M steps. Documented honestly; CartPole is the matched reference.

---

## GRPO and the RLVR paradigm

**RLVR** = Reinforcement Learning with Verifiable Rewards. Instead of training a
reward model from human preferences (classic RLHF), you score generations with a
deterministic checker: unit tests, exact-match math answers, compilers.

**GRPO** (Group Relative Policy Optimization; Shao et al., DeepSeekMath 2024)
drops the critic entirely. For each prompt it samples a *group* of completions,
uses the group-mean reward as the baseline, and updates with a PPO-style clipped
objective plus a KL penalty toward a reference policy.

Why this matters in 2026: it is the post-training method behind DeepSeek-R1 /
R2-class open reasoning models, and Hugging Face TRL ships `GRPOTrainer` you can
point at a custom `reward_funcs` list.

### Our setup

| Knob | Choice |
|------|--------|
| Model | Qwen2.5-0.5B-Instruct (1.5B OOMs on 24GB without LoRA/vLLM) |
| Task | GSM8K |
| Reward | Exact numeric match (+ small `\boxed{}` format bonus) |
| Generations / prompt | 4 session / 8 full protocol |
| Seeds | 3 |
| Framework | TRL `GRPOTrainer` |

Code: [`grpo-verifiable-rewards/`](../grpo-verifiable-rewards/).

### Results

Session protocol: Qwen2.5-0.5B-Instruct, GSM8K n_train=512 / n_eval=100,
`num_generations=4`, 32 steps × 3 seeds (see `grpo-verifiable-rewards/results/`).

| Checkpoint | pass@1 | Notes |
|------------|--------|-------|
| Base (no GRPO) | **0.36** | greedy |
| Seed 1 final | **0.39** | +0.03 |
| Seed 2 final | **0.40** | +0.04 |
| Seed 3 final | **0.38** | +0.02 |
| Trained mean | **0.39 ± 0.008** | all seeds above base |

Small absolute deltas, but **directionally consistent across seeds** — the maturity
signal for short RLVR runs. Scale model/gens/data for larger lifts.

---

## ERA is already RLVR

| RLVR / GRPO concept | ERA equivalent |
|---------------------|----------------|
| Policy (what to generate next) | PUCT node selection + LLM mutation |
| Action | Mutated Python program |
| Verifiable reward | Sandbox execution → `SCORE=` (R²/KGE on held-out data) |
| Group sampling (`num_generations=8`) | Expanding multiple children from a selected node |
| Advantage = reward − group mean | `rank_score` normalization in the PUCT formula |
| KL / stay-near-reference | Depth penalty + tie demotion (anti hot-streak) |
| No critic / value model | No critic — the sandbox is the oracle |
| Policy improvement | Tree growth: high-scoring nodes get more visits |

Both systems refuse to trust a learned preference model when a ground-truth
checker exists. Both treat the generator (LLM) as a proposal distribution over
discrete structured objects. Both live or die by **honest held-out scoring** —
ERA's three-way train/eval/test split and pessimistic `min(cv, eval)` score are
the scientific-ML version of not training on the test set.

The difference is domain packaging: GRPO packages this for token sequences and
LLM post-training; ERA packages it for program search in a scientific fitness
landscape. Same skeleton.

### What GRPO taught me about ERA (and vice versa)

- **Group baselines are just another way to say "normalize within a cohort."**
  ERA's rank_score and GRPO's group-mean advantage are cousins.
- **Diversity fixes matter.** ERA's tie-demotion / depth penalty and GRPO's
  length-bias / Dr.GRPO corrections are the same class of pathology: the
  optimizer gaming a proxy.
- **The verifier is the product.** A beautiful policy update on a leaky reward
  is worthless. ERA's sandbox gates and GSM8K exact-match are both statements
  of that principle.

---

## What's next

1. Scale GRPO to harder verifiers (code unit tests, chemistry property oracles)
2. Treat ERA's v3 idea layer as a **curriculum** over the proposal distribution
3. Keep publishing seed-aware curves — the field has moved past single-run demos

---

## Reproduce

```bash
cd /mnt/c/mnt/00-rl-portfolio/ppo-from-scratch
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
bash run_cartpole.sh && bash run_lunar.sh
```

```bash
cd /mnt/c/mnt/00-rl-portfolio/grpo-verifiable-rewards
source ~/anaconda3/etc/profile.d/conda.sh && conda activate train-spectral-model-production
bash run_smoke.sh   # then full seeds via train_grpo.py
```

## References

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017)
- Huang et al., *The 37 Implementation Details of PPO* (ICLR Blog Track 2022)
- Shao et al., *DeepSeekMath* (2024) — GRPO
- CleanRL `ppo.py` / Open RL Benchmark
- Aygün et al., *Empirical Research Assistance*, Nature 2026 — ERA
- Hugging Face TRL `GRPOTrainer` docs

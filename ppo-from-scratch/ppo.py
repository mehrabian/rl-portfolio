"""PPO from scratch — CleanRL-style single-file core.

Implements the 13 core PPO implementation details from Huang et al.
(ICLR Blog Track 2022). Designed to match CleanRL ppo.py curves on
classic-control discrete envs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

import importlib

_cfg = importlib.import_module("00-config")


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal init — CleanRL / openai-baselines convention."""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """Shared MLP trunk with separate policy and value heads."""

    def __init__(
        self,
        envs: gym.vector.VectorEnv,
        hidden_size: int = _cfg.HIDDEN_SIZE,
    ) -> None:
        super().__init__()
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        n_actions = int(envs.single_action_space.n)

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, n_actions), std=0.01),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def make_env(env_id: str, seed: int, idx: int, normalize_obs: bool = False) -> callable:
    """Factory for SyncVectorEnv workers."""

    def thunk() -> gym.Env:
        env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if normalize_obs:
            # Running mean/var obs normalization — important for LunarLander scale.
            env = gym.wrappers.NormalizeObservation(env)
            env = gym.wrappers.TransformObservation(
                env,
                lambda obs: np.clip(obs, -10, 10),
                observation_space=env.observation_space,
            )
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env

    return thunk


@dataclass
class TrainResult:
    env_id: str
    seed: int
    final_mean_return: float
    episodic_returns: list[float]
    global_steps_at_episode: list[int]
    metrics_history: list[dict[str, float]]
    elapsed_sec: float
    checkpoint_path: str


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation over a rollout of shape (T, N)."""
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae_lam = 0.0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - next_done
            next_values = next_value
        else:
            next_non_terminal = 1.0 - dones[t + 1]
            next_values = values[t + 1]
        delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        advantages[t] = last_gae_lam
    returns = advantages + values
    return advantages, returns


def train_ppo(
    env_id: str,
    seed: int,
    *,
    use_wandb: bool = False,
    wandb_run_name: str | None = None,
    device_str: str | None = None,
) -> TrainResult:
    """Run one PPO training seed. Raises if required config/env/device missing."""
    if env_id not in _cfg.ENV_CONFIGS:
        raise KeyError(
            f"Unknown env_id={env_id!r}. Known: {sorted(_cfg.ENV_CONFIGS.keys())}"
        )

    env_cfg = _cfg.ENV_CONFIGS[env_id]
    device_name = device_str if device_str is not None else _cfg.DEVICE
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "DEVICE=cuda but torch.cuda.is_available() is False. "
            "Fix CUDA / GPU access before training."
        )
    device = torch.device(device_name)

    _cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _cfg.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    # Seeding
    random_seed = int(seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True

    num_envs = int(env_cfg["num_envs"])
    num_steps = int(env_cfg["num_steps"])
    total_timesteps = int(env_cfg["total_timesteps"])
    learning_rate = float(env_cfg["learning_rate"])
    num_minibatches = int(env_cfg["num_minibatches"])
    update_epochs = int(env_cfg["update_epochs"])
    ent_coef = float(env_cfg["ent_coef"])
    hidden_size = int(env_cfg.get("hidden_size", _cfg.HIDDEN_SIZE))
    normalize_obs = bool(env_cfg.get("normalize_obs", False))

    batch_size = num_envs * num_steps
    if batch_size % num_minibatches != 0:
        raise ValueError(
            f"batch_size={batch_size} not divisible by num_minibatches={num_minibatches}"
        )
    minibatch_size = batch_size // num_minibatches
    num_iterations = total_timesteps // batch_size

    envs = gym.vector.SyncVectorEnv(
        [
            make_env(env_id, random_seed, i, normalize_obs=normalize_obs)
            for i in range(num_envs)
        ]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), (
        f"Only Discrete action spaces supported; got {type(envs.single_action_space)}"
    )

    agent = Agent(envs, hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    # Rollout buffers
    obs = torch.zeros((num_steps, num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((num_steps, num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((num_steps, num_envs)).to(device)
    rewards = torch.zeros((num_steps, num_envs)).to(device)
    dones = torch.zeros((num_steps, num_envs)).to(device)  # terminations only (for GAE)
    values = torch.zeros((num_steps, num_envs)).to(device)

    wandb_run: Any = None
    if use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=_cfg.WANDB_PROJECT,
            entity=_cfg.WANDB_ENTITY,
            name=wandb_run_name or f"{env_id}__seed{seed}",
            config={
                "env_id": env_id,
                "seed": seed,
                **env_cfg,
                "gamma": _cfg.GAMMA,
                "gae_lambda": _cfg.GAE_LAMBDA,
                "clip_coef": _cfg.CLIP_COEF,
                "vf_coef": _cfg.VF_COEF,
                "max_grad_norm": _cfg.MAX_GRAD_NORM,
                "norm_adv": _cfg.NORM_ADV,
                "clip_vloss": _cfg.CLIP_VLOSS,
                "anneal_lr": _cfg.ANNEAL_LR,
            },
            reinit=True,
        )

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=random_seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(num_envs).to(device)  # terminations only

    episodic_returns: list[float] = []
    global_steps_at_episode: list[int] = []
    metrics_history: list[dict[str, float]] = []
    recent_returns: list[float] = []

    print(
        f"[PPO] env={env_id} seed={seed} device={device} "
        f"iters={num_iterations} batch={batch_size} total_steps={total_timesteps}"
    )

    for iteration in range(1, num_iterations + 1):
        if _cfg.ANNEAL_LR:
            frac = 1.0 - (iteration - 1.0) / num_iterations
            lr_now = frac * learning_rate
            optimizer.param_groups[0]["lr"] = lr_now

        for step in range(num_steps):
            global_step += num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terminations, truncations, infos = envs.step(
                action.cpu().numpy()
            )
            # CRITICAL: GAE must bootstrap across time-limit truncations.
            # Only true terminations cut the bootstrap. Mixing truncations into
            # done (common Gymnasium footgun) kills LunarLander learning.
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs = torch.Tensor(next_obs_np).to(device)
            next_done = torch.Tensor(terminations.astype(np.float32)).to(device)

            # Gymnasium >=1.0 vector API: episode stats live in infos["episode"]
            # with boolean mask infos["_episode"] (NOT final_info).
            if "episode" in infos and "_episode" in infos:
                ep_mask = infos["_episode"]
                ep_returns = infos["episode"]["r"]
                ep_lengths = infos["episode"]["l"]
                for i in range(num_envs):
                    if not bool(ep_mask[i]):
                        continue
                    ep_ret = float(ep_returns[i])
                    ep_len = float(ep_lengths[i])
                    episodic_returns.append(ep_ret)
                    global_steps_at_episode.append(global_step)
                    recent_returns.append(ep_ret)
                    if len(recent_returns) > 100:
                        recent_returns.pop(0)
                    if use_wandb and wandb_run is not None:
                        wandb_run.log(
                            {
                                "charts/episodic_return": ep_ret,
                                "charts/episodic_length": ep_len,
                                "charts/global_step": global_step,
                            },
                            step=global_step,
                        )

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages, returns = compute_gae(
                rewards=rewards,
                dones=dones,
                values=values,
                next_value=next_value,
                next_done=next_done,
                gamma=_cfg.GAMMA,
                gae_lambda=_cfg.GAE_LAMBDA,
            )

        # Flatten rollout
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(batch_size)
        clipfracs: list[float] = []
        approx_kls: list[float] = []
        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropy_losses: list[float] = []

        for _epoch in range(update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds],
                    b_actions.long()[mb_inds],
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(
                        float(((ratio - 1.0).abs() > _cfg.CLIP_COEF).float().mean().item())
                    )
                    approx_kls.append(float(approx_kl.item()))

                mb_advantages = b_advantages[mb_inds]
                if _cfg.NORM_ADV:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                # Policy loss (clipped surrogate)
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - _cfg.CLIP_COEF, 1 + _cfg.CLIP_COEF
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if _cfg.CLIP_VLOSS:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -_cfg.CLIP_COEF,
                        _cfg.CLIP_COEF,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + v_loss * _cfg.VF_COEF

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), _cfg.MAX_GRAD_NORM)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))

            if _cfg.TARGET_KL is not None and len(approx_kls) > 0:
                if approx_kls[-1] > _cfg.TARGET_KL:
                    break

        y_pred = b_values.cpu().numpy()
        y_true = b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)

        mean_return_100 = float(np.mean(recent_returns)) if recent_returns else float("nan")
        metrics = {
            "iteration": float(iteration),
            "global_step": float(global_step),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropy_losses)),
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else float("nan"),
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else float("nan"),
            "explained_variance": explained_var,
            "mean_episodic_return_100": mean_return_100,
            "sps": float(int(global_step / (time.time() - start_time))),
        }
        metrics_history.append(metrics)

        if iteration % _cfg.LOG_INTERVAL_UPDATES == 0 or iteration == 1:
            print(
                f"  iter={iteration:5d}/{num_iterations} step={global_step:7d} "
                f"ret100={mean_return_100:7.1f} "
                f"pg={metrics['policy_loss']:.4f} v={metrics['value_loss']:.4f} "
                f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f} "
                f"sps={metrics['sps']:.0f}"
            )

        if use_wandb and wandb_run is not None:
            wandb_run.log(
                {
                    "losses/policy_loss": metrics["policy_loss"],
                    "losses/value_loss": metrics["value_loss"],
                    "losses/entropy": metrics["entropy"],
                    "losses/approx_kl": metrics["approx_kl"],
                    "losses/clipfrac": metrics["clipfrac"],
                    "losses/explained_variance": metrics["explained_variance"],
                    "charts/mean_episodic_return_100": mean_return_100,
                    "charts/SPS": metrics["sps"],
                    "charts/learning_rate": metrics["learning_rate"],
                },
                step=global_step,
            )

    ckpt_path = _cfg.CHECKPOINTS_DIR / f"{env_id}__seed{seed}.pt"
    torch.save(
        {
            "agent_state_dict": agent.state_dict(),
            "env_id": env_id,
            "seed": seed,
            "final_mean_return": float(np.mean(recent_returns)) if recent_returns else float("nan"),
            "config": env_cfg,
        },
        ckpt_path,
    )

    final_mean = float(np.mean(recent_returns[-100:])) if recent_returns else float("nan")
    elapsed = time.time() - start_time
    print(
        f"[PPO DONE] env={env_id} seed={seed} final_mean_return={final_mean:.2f} "
        f"episodes={len(episodic_returns)} elapsed={elapsed:.1f}s ckpt={ckpt_path}"
    )

    if use_wandb and wandb_run is not None:
        wandb_run.summary["final_mean_return"] = final_mean
        wandb_run.finish()

    envs.close()
    return TrainResult(
        env_id=env_id,
        seed=seed,
        final_mean_return=final_mean,
        episodic_returns=episodic_returns,
        global_steps_at_episode=global_steps_at_episode,
        metrics_history=metrics_history,
        elapsed_sec=elapsed,
        checkpoint_path=str(ckpt_path),
    )


def evaluate_checkpoint(
    checkpoint_path: str,
    *,
    n_episodes: int | None = None,
    render: bool = False,
    device_str: str | None = None,
) -> dict[str, float]:
    """Load a checkpoint and evaluate mean episodic return."""
    n_eps = n_episodes if n_episodes is not None else _cfg.EVAL_EPISODES
    device_name = device_str if device_str is not None else _cfg.DEVICE
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda but CUDA unavailable")
    device = torch.device(device_name)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    env_id = ckpt["env_id"]
    seed = int(ckpt["seed"])
    env_cfg = ckpt.get("config", {})
    hidden_size = int(env_cfg.get("hidden_size", _cfg.HIDDEN_SIZE))
    normalize_obs = bool(env_cfg.get("normalize_obs", False))

    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    # Build a dummy vector env just to construct Agent with correct dims
    dummy = gym.vector.SyncVectorEnv(
        [make_env(env_id, seed, 0, normalize_obs=normalize_obs)]
    )
    agent = Agent(dummy, hidden_size=hidden_size).to(device)
    agent.load_state_dict(ckpt["agent_state_dict"])
    agent.eval()
    dummy.close()

    # Eval without running NormalizeObservation stats transfer is imperfect;
    # report raw-env returns when normalize_obs was used during training.
    if normalize_obs:
        print(
            "[WARN] Checkpoint trained with NormalizeObservation; "
            "eval env is unnormalized — returns are indicative only."
        )

    returns: list[float] = []
    lengths: list[float] = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done = False
        ep_ret = 0.0
        ep_len = 0
        while not done:
            with torch.no_grad():
                obs_t = torch.Tensor(obs).unsqueeze(0).to(device)
                action, _, _, _ = agent.get_action_and_value(obs_t)
            obs, reward, terminated, truncated, _ = env.step(int(action.item()))
            done = bool(terminated or truncated)
            ep_ret += float(reward)
            ep_len += 1
        returns.append(ep_ret)
        lengths.append(float(ep_len))

    env.close()
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "n_episodes": float(n_eps),
    }

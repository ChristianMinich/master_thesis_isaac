"""Train ``RLPolicyAgent``'s MLP with PPO in the pure-Python proxy environment.

No Isaac Sim import anywhere in this file -- training runs entirely against
``agents/rl_proxy_env.ProxyNavEnv`` (a kinematic approximation, see that
module's docstring), which is the whole point: Isaac Sim rollouts are much
too slow to serve as PPO's inner loop. Run with:

    PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_rl_policy.py

(``<isaacsim>/python.sh`` is used only because it is the Python interpreter
in this environment that actually has torch/numpy installed -- no Isaac Sim
app is started, see PLAN_BENCHMARK_RL.md.)

Algorithm: vanilla clipped-surrogate PPO (Schulman et al. 2017) with GAE
advantages, implemented directly in PyTorch (no rsl_rl/isaaclab dependency,
per the task brief -- those are for Isaac Lab ``ManagerBasedRLEnv``s, this is
a plain custom env). ``NUM_ENVS`` independent :class:`ProxyNavEnv` instances
are stepped in a Python loop each tick (cheap -- pure arithmetic, no sim),
while the policy forward/backward pass is batched across all of them.

Logs per-iteration scalars (``rollout/mean_reward``, ``rollout/success_rate``,
``loss/policy``, ``loss/value``, ``loss/entropy``, ``ppo/clip_fraction``) to
TensorBoard event files under ``runs/navbench_rl_policy/tb/`` -- view with
``tensorboard --logdir runs/navbench_rl_policy/tb``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

from navbench.agents.rl_policy import ACTION_DIM, OBS_DIM, DEFAULT_CHECKPOINT, PolicyNet
from navbench.agents.rl_proxy_env import PROXY_MAX_EPISODE_TIME_S, ProxyNavEnv

DEFAULT_TB_LOG_DIR = DEFAULT_CHECKPOINT.parent / "tb"
"""``runs/navbench_rl_policy/tb/`` -- TensorBoard event files land here; view
with ``tensorboard --logdir runs/navbench_rl_policy/tb``."""

NUM_ENVS = 64
ROLLOUT_STEPS = 128
ITERATIONS = 600
"""Raised from round 1-3's 150 after the round-4 sensor-grounded-perception
migration (FOV-respecting visibility, dense reward gated on it -- see
``rl_proxy_env.py``'s docstring): 150 iterations plateaued around proxy
success_rate ~0.1-0.25 with entropy still at ~2.3 (nowhere near converged) --
the partially-observable task is genuinely harder, since the policy now also
has to learn *when it can't see anything*, not just how to servo once it can.
Actually run at 600 iterations (this session): proxy success_rate climbed
smoothly and essentially monotonically past that plateau to 0.73-0.88 over
the last ~10 iterations, entropy falling to ~0.1-0.3, with no entropy-coef or
reward-shaping change needed -- i.e. PPO/GAE alone learned a working search
strategy from the terminal success bonus's credit propagating backward
through blind-period actions, not a hand-coded scan fallback. See
PLAN_BENCHMARK_RL.md's round-4 section for the full curve."""
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
LEARNING_RATE = 3e-4
EPOCHS_PER_UPDATE = 8
NUM_MINIBATCHES = 4
ENTROPY_COEF = 0.001
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5
SEED = 7


def _compute_gae(
    rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(advantages, returns)``, each shaped ``(ROLLOUT_STEPS, NUM_ENVS)``.

    ``values``/``last_values`` already include the bootstrap value of the
    observation one step past the rollout; ``dones[t]`` marks that the
    transition at ``t`` ended an episode (so the bootstrap must not cross it).
    """
    advantages = np.zeros_like(rewards)
    gae = np.zeros(rewards.shape[1], dtype=np.float32)
    next_value = last_values
    for t in reversed(range(rewards.shape[0])):
        mask = 1.0 - dones[t]
        delta = rewards[t] + GAMMA * next_value * mask - values[t]
        gae = delta + GAMMA * GAE_LAMBDA * mask * gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def train(
    num_envs: int = NUM_ENVS,
    iterations: int = ITERATIONS,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    tb_log_dir: Path = DEFAULT_TB_LOG_DIR,
    seed: int = SEED,
) -> dict:
    """Run PPO training end to end, save the trained weights, log to TensorBoard.

    Returns a small dict of final diagnostics (last iteration's mean reward
    and success rate) so a caller/smoke test can sanity-check training
    actually worked without re-parsing stdout.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    envs = [ProxyNavEnv(seed=seed * 1000 + i) for i in range(num_envs)]
    obs = np.stack([env.reset() for env in envs], axis=0)  # (num_envs, OBS_DIM)

    net = PolicyNet(obs_dim=OBS_DIM, action_dim=ACTION_DIM)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)

    tb_log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_log_dir))

    episodes_completed = 0
    last_diag = {"mean_reward": float("nan"), "success_rate": float("nan")}

    for iteration in range(iterations):
        buf_obs = np.zeros((ROLLOUT_STEPS, num_envs, OBS_DIM), dtype=np.float32)
        buf_actions = np.zeros((ROLLOUT_STEPS, num_envs, ACTION_DIM), dtype=np.float32)
        buf_logp = np.zeros((ROLLOUT_STEPS, num_envs), dtype=np.float32)
        buf_values = np.zeros((ROLLOUT_STEPS, num_envs), dtype=np.float32)
        buf_rewards = np.zeros((ROLLOUT_STEPS, num_envs), dtype=np.float32)
        buf_dones = np.zeros((ROLLOUT_STEPS, num_envs), dtype=np.float32)

        episode_rewards = np.zeros(num_envs, dtype=np.float32)
        finished_rewards: list[float] = []
        finished_successes: list[bool] = []

        for t in range(ROLLOUT_STEPS):
            obs_tensor = torch.from_numpy(obs)
            with torch.no_grad():
                mean, log_std, value = net(obs_tensor)
                std = torch.exp(log_std)
                dist = Normal(mean, std)
                raw_action = dist.sample()
                logp = dist.log_prob(raw_action).sum(-1)
            action_np = raw_action.numpy()
            clipped_action = np.clip(action_np, -1.0, 1.0)

            buf_obs[t] = obs
            buf_actions[t] = action_np
            buf_logp[t] = logp.numpy()
            buf_values[t] = value.numpy()

            next_obs = np.zeros_like(obs)
            for i, env in enumerate(envs):
                result = env.step(clipped_action[i])
                episode_rewards[i] += result.reward
                buf_rewards[t, i] = result.reward
                buf_dones[t, i] = 1.0 if result.done else 0.0
                if result.done:
                    episodes_completed += 1
                    finished_rewards.append(float(episode_rewards[i]))
                    finished_successes.append(result.success)
                    episode_rewards[i] = 0.0
                    next_obs[i] = env.reset()
                else:
                    next_obs[i] = result.observation
            obs = next_obs

        with torch.no_grad():
            _, _, last_values = net(torch.from_numpy(obs))
        advantages, returns = _compute_gae(
            buf_rewards, buf_values, buf_dones, last_values.numpy()
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        flat_obs = torch.from_numpy(buf_obs.reshape(-1, OBS_DIM))
        flat_actions = torch.from_numpy(buf_actions.reshape(-1, ACTION_DIM))
        flat_logp_old = torch.from_numpy(buf_logp.reshape(-1))
        flat_advantages = torch.from_numpy(advantages.reshape(-1))
        flat_returns = torch.from_numpy(returns.reshape(-1))

        batch_size = flat_obs.shape[0]
        minibatch_size = batch_size // NUM_MINIBATCHES
        update_policy_losses: list[float] = []
        update_value_losses: list[float] = []
        update_entropies: list[float] = []
        update_clip_fractions: list[float] = []
        for _epoch in range(EPOCHS_PER_UPDATE):
            permutation = rng.permutation(batch_size)
            for start in range(0, batch_size, minibatch_size):
                idx = permutation[start : start + minibatch_size]
                idx_t = torch.from_numpy(idx)

                mean, log_std, value = net(flat_obs[idx_t])
                std = torch.exp(log_std)
                dist = Normal(mean, std)
                new_logp = dist.log_prob(flat_actions[idx_t]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                ratio = torch.exp(new_logp - flat_logp_old[idx_t])
                adv = flat_advantages[idx_t]
                surrogate1 = ratio * adv
                surrogate2 = torch.clamp(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO) * adv
                policy_loss = -torch.min(surrogate1, surrogate2).mean()
                value_loss = nn.functional.mse_loss(value, flat_returns[idx_t])
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                clip_fraction = ((ratio - 1.0).abs() > CLIP_RATIO).float().mean()
                update_policy_losses.append(float(policy_loss.item()))
                update_value_losses.append(float(value_loss.item()))
                update_entropies.append(float(entropy.item()))
                update_clip_fractions.append(float(clip_fraction.item()))

        mean_reward = float(np.mean(finished_rewards)) if finished_rewards else float("nan")
        success_rate = float(np.mean(finished_successes)) if finished_successes else float("nan")
        mean_policy_loss = float(np.mean(update_policy_losses))
        mean_value_loss = float(np.mean(update_value_losses))
        mean_entropy = float(np.mean(update_entropies))
        mean_clip_fraction = float(np.mean(update_clip_fractions))
        last_diag = {"mean_reward": mean_reward, "success_rate": success_rate}

        writer.add_scalar("rollout/mean_reward", mean_reward, iteration)
        writer.add_scalar("rollout/success_rate", success_rate, iteration)
        writer.add_scalar("rollout/episodes_completed", episodes_completed, iteration)
        writer.add_scalar("loss/policy", mean_policy_loss, iteration)
        writer.add_scalar("loss/value", mean_value_loss, iteration)
        writer.add_scalar("loss/entropy", mean_entropy, iteration)
        writer.add_scalar("ppo/clip_fraction", mean_clip_fraction, iteration)

        print(
            f"[train_rl_policy] iter={iteration:03d} episodes_completed={episodes_completed:5d} "
            f"this_iter_episodes={len(finished_rewards):3d} mean_reward={mean_reward:7.2f} "
            f"success_rate={success_rate:5.2f} policy_loss={mean_policy_loss:7.4f} "
            f"value_loss={mean_value_loss:7.4f} entropy={mean_entropy:6.3f} "
            f"clip_frac={mean_clip_fraction:5.3f}",
            flush=True,
        )

    writer.flush()
    writer.close()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "obs_dim": OBS_DIM,
            "action_dim": ACTION_DIM,
            "horizon_s": PROXY_MAX_EPISODE_TIME_S,
            "episodes_completed": episodes_completed,
        },
        checkpoint_path,
    )
    print(f"[train_rl_policy] saved checkpoint to {checkpoint_path}", flush=True)
    print(f"[train_rl_policy] TensorBoard logs at {tb_log_dir}", flush=True)
    return {**last_diag, "episodes_completed": episodes_completed, "tb_log_dir": str(tb_log_dir)}


if __name__ == "__main__":
    start = time.time()
    diagnostics = train()
    elapsed = time.time() - start
    print(
        f"[train_rl_policy] DONE in {elapsed:.1f}s -- "
        f"episodes_completed={diagnostics['episodes_completed']} "
        f"final_mean_reward={diagnostics['mean_reward']:.2f} "
        f"final_success_rate={diagnostics['success_rate']:.2f}",
        flush=True,
    )

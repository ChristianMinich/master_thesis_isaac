"""Framework-independent PPO: rollout storage, GAE, clipped-surrogate update.

No Isaac / rsl_rl dependency -- only torch. Mirrors the conventions used by
rl/isaac_lab/ (RSL-RL) so the two are directly comparable:
  - asymmetric critic: actor and critic may see different observations
  - "time_outs" bootstrap the value function instead of cutting the GAE chain
  - adaptive KL learning-rate schedule (optional)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from rl.general.actor_critic import MLPActorCritic


@dataclass
class PPOConfig:
    num_envs: int
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 3e-4
    schedule: str = "adaptive"  # "adaptive" (KL-based) or "fixed"
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    clip_param: float = 0.2
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    device: str = "cpu"


class RolloutBuffer:
    def __init__(self, cfg: PPOConfig, actor_obs_dim: int, critic_obs_dim: int, action_dim: int) -> None:
        self.cfg = cfg
        T, N = cfg.num_steps_per_env, cfg.num_envs
        device = cfg.device
        self.actor_obs = torch.zeros(T, N, actor_obs_dim, device=device)
        self.critic_obs = torch.zeros(T, N, critic_obs_dim, device=device)
        self.actions = torch.zeros(T, N, action_dim, device=device)
        self.rewards = torch.zeros(T, N, device=device)
        self.dones = torch.zeros(T, N, device=device)  # terminated OR truncated (episode boundary)
        self.time_outs = torch.zeros(T, N, device=device)  # truncated only (value bootstrap)
        self.values = torch.zeros(T, N, device=device)
        self.log_probs = torch.zeros(T, N, device=device)
        self.advantages = torch.zeros(T, N, device=device)
        self.returns = torch.zeros(T, N, device=device)
        self.step = 0

    def add(self, actor_obs, critic_obs, actions, rewards, dones, time_outs, values, log_probs) -> None:
        i = self.step
        self.actor_obs[i] = actor_obs
        self.critic_obs[i] = critic_obs
        self.actions[i] = actions
        self.rewards[i] = rewards
        self.dones[i] = dones
        self.time_outs[i] = time_outs
        self.values[i] = values
        self.log_probs[i] = log_probs
        self.step += 1

    def compute_returns(self, last_values: torch.Tensor) -> None:
        """GAE-Lambda. Timeouts bootstrap through the value function instead of truncating the return."""
        cfg = self.cfg
        # timeout bootstrap: add gamma * V(s_{t+1}) at timeout steps using the *next* value in the buffer,
        # or last_values for the final step, so truncation doesn't get treated as a bad terminal state.
        next_values = torch.cat([self.values[1:], last_values.unsqueeze(0)], dim=0)
        rewards = self.rewards + cfg.gamma * next_values * self.time_outs

        advantage = torch.zeros(cfg.num_envs, device=cfg.device)
        for t in reversed(range(cfg.num_steps_per_env)):
            next_value = last_values if t == cfg.num_steps_per_env - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = rewards[t] + cfg.gamma * next_value * not_done - self.values[t]
            advantage = delta + cfg.gamma * cfg.lam * not_done * advantage
            self.advantages[t] = advantage
            self.returns[t] = advantage + self.values[t]
        self.step = 0

    def mini_batches(self):
        cfg = self.cfg
        T, N = cfg.num_steps_per_env, cfg.num_envs
        batch_size = T * N
        mb_size = batch_size // cfg.num_mini_batches
        indices = torch.randperm(batch_size, device=cfg.device)

        flat_actor_obs = self.actor_obs.reshape(batch_size, -1)
        flat_critic_obs = self.critic_obs.reshape(batch_size, -1)
        flat_actions = self.actions.reshape(batch_size, -1)
        flat_log_probs = self.log_probs.reshape(batch_size)
        flat_advantages = self.advantages.reshape(batch_size)
        flat_returns = self.returns.reshape(batch_size)
        flat_values = self.values.reshape(batch_size)

        adv = flat_advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for start in range(0, batch_size, mb_size):
            mb_idx = indices[start : start + mb_size]
            yield (
                flat_actor_obs[mb_idx],
                flat_critic_obs[mb_idx],
                flat_actions[mb_idx],
                flat_log_probs[mb_idx],
                adv[mb_idx],
                flat_returns[mb_idx],
                flat_values[mb_idx],
            )


def clipped_surrogate_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    cfg: PPOConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clipped-surrogate policy loss + (optionally clipped) value loss + combined loss.

    Shared by PPO.update's mini-batch loop and RecurrentPPO.update's whole-sequence loop --
    same PPO math either way, only how the batch is sliced differs (mini-batched vs. a whole
    recurrent rollout, see ppo_recurrent.py's module docstring for why)."""
    ratio = torch.exp(log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    if cfg.use_clipped_value_loss:
        value_clipped = old_values + (values - old_values).clamp(-cfg.clip_param, cfg.clip_param)
        value_loss = torch.max((values - returns).pow(2), (value_clipped - returns).pow(2)).mean()
    else:
        value_loss = (values - returns).pow(2).mean()

    loss = policy_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy.mean()
    return loss, policy_loss, value_loss


class PPO:
    """Feedforward-policy PPO. See RecurrentPPO for the GRU variant."""

    def __init__(self, policy: MLPActorCritic, cfg: PPOConfig) -> None:
        self.policy = policy.to(cfg.device)
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.learning_rate)
        self.learning_rate = cfg.learning_rate

    def act(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            action, log_prob = self.policy.act(actor_obs)
            value = self.policy.value(critic_obs)
        return action, log_prob, value

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        cfg = self.cfg
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        num_updates = 0

        for _epoch in range(cfg.num_learning_epochs):
            for actor_obs, critic_obs, actions, old_log_probs, advantages, returns, old_values in buffer.mini_batches():
                log_probs, entropy, values = self.policy.evaluate(actor_obs, critic_obs, actions)

                if cfg.schedule == "adaptive":
                    with torch.no_grad():
                        kl = (old_log_probs - log_probs).mean().clamp_min(0.0)
                        # cheap symmetric-ish KL proxy: exact Normal KL isn't needed for the LR heuristic
                        if kl > cfg.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl < cfg.desired_kl / 2.0 and kl > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for group in self.optimizer.param_groups:
                            group["lr"] = self.learning_rate
                        stats["kl"] += kl.item()

                loss, policy_loss, value_loss = clipped_surrogate_loss(
                    log_probs, old_log_probs, advantages, values, old_values, returns, entropy, cfg
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.mean().item()
                num_updates += 1

        for k in ("policy_loss", "value_loss", "entropy", "kl"):
            stats[k] /= max(num_updates, 1)
        stats["learning_rate"] = self.learning_rate
        return stats

    def save(self, path: str) -> None:
        torch.save({"policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict()}, path)

    def load(self, path: str, map_location: str | None = None) -> None:
        ckpt = torch.load(path, map_location=map_location or self.cfg.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])

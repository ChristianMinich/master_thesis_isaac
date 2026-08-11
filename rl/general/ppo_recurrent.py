"""PPO update for the GRU (RecurrentActorCritic) policy.

Reuses RolloutBuffer's (T, num_envs, ...) storage from ppo.py directly --
GRU sequences are unrolled over the whole rollout per env, with hidden state
zeroed at episode boundaries (`dones`), matching RSL-RL's truncated-BPTT
convention for recurrent PPO.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rl.general.actor_critic import RecurrentActorCritic
from rl.general.ppo import PPOConfig, RolloutBuffer


class RecurrentPPO:
    def __init__(self, policy: RecurrentActorCritic, cfg: PPOConfig) -> None:
        self.policy = policy.to(cfg.device)
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.learning_rate)
        self.learning_rate = cfg.learning_rate

    def update(
        self,
        buffer: RolloutBuffer,
        actor_hidden0: torch.Tensor,
        critic_hidden0: torch.Tensor,
    ) -> dict[str, float]:
        """Whole-rollout recurrent update (no mini-batching over time; RSL-RL does the same for RNNs --
        splitting a GRU sequence into random mini-batches would break the recurrence)."""
        cfg = self.cfg
        # (T, N, ...) -> (N, T, ...) for GRU batch_first
        actor_obs = buffer.actor_obs.transpose(0, 1)
        critic_obs = buffer.critic_obs.transpose(0, 1)
        actions = buffer.actions.transpose(0, 1)
        old_log_probs = buffer.log_probs.transpose(0, 1)
        advantages = buffer.advantages.transpose(0, 1)
        returns = buffer.returns.transpose(0, 1)
        old_values = buffer.values.transpose(0, 1)
        reset_mask = buffer.dones.transpose(0, 1).bool()

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        for _epoch in range(cfg.num_learning_epochs):
            log_probs, entropy, values = self.policy.evaluate_sequence(
                actor_obs, critic_obs, actions, actor_hidden0, critic_hidden0, reset_mask
            )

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

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
            self.optimizer.step()

            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.mean().item()

        for k in stats:
            stats[k] /= cfg.num_learning_epochs
        stats["learning_rate"] = self.learning_rate
        return stats

    def save(self, path: str) -> None:
        torch.save({"policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict()}, path)

    def load(self, path: str, map_location: str | None = None) -> None:
        ckpt = torch.load(path, map_location=map_location or self.cfg.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])

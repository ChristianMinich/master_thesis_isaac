"""Framework-independent PPO actor-critic networks.

Two variants, both supporting an asymmetric critic (critic_obs_dim may differ
from actor_obs_dim -- e.g. privileged simulator state the actor never sees):

- MLPActorCritic: feedforward Gaussian policy + value function.
- RecurrentActorCritic: same, with a GRU trunk shared by actor and critic
  heads, for tasks where the optimal action depends on history the current
  observation alone doesn't carry (e.g. partial sensor occlusion near a door).

Actions are unbounded Gaussian (state-independent log-std); callers are
expected to clip/scale in the environment, matching common PPO practice
(RSL-RL/Isaac Lab do the same) so this matches the isaac_lab/ implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(input_dim: int, hidden_dims: list[int], output_dim: int, activation=nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), activation()]
        last = h
    layers.append(nn.Linear(last, output_dim))
    return nn.Sequential(*layers)


class MLPActorCritic(nn.Module):
    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        actor_hidden_dims: list[int] | None = None,
        critic_hidden_dims: list[int] | None = None,
        init_noise_std: float = 1.0,
    ) -> None:
        super().__init__()
        actor_hidden_dims = actor_hidden_dims or [256, 256, 128]
        critic_hidden_dims = critic_hidden_dims or [256, 256, 128]

        self.actor = _mlp(actor_obs_dim, actor_hidden_dims, action_dim)
        self.critic = _mlp(critic_obs_dim, critic_hidden_dims, 1)
        self.log_std = nn.Parameter(torch.log(torch.full((action_dim,), init_noise_std)))

    def _distribution(self, actor_obs: torch.Tensor) -> Normal:
        mean = self.actor(actor_obs)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, actor_obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action. Returns (action, log_prob) -- log_prob is the mean action's under deterministic=True."""
        dist = self._distribution(actor_obs)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate(
        self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy, value) for given actions -- used in the PPO update."""
        dist = self._distribution(actor_obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(critic_obs).squeeze(-1)
        return log_prob, entropy, value

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


class RecurrentActorCritic(nn.Module):
    """GRU-trunk actor-critic. Hidden state shape: (num_layers, num_envs, hidden_dim)."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        rnn_hidden_dim: int = 128,
        rnn_num_layers: int = 1,
        actor_head_dims: list[int] | None = None,
        critic_head_dims: list[int] | None = None,
        init_noise_std: float = 1.0,
    ) -> None:
        super().__init__()
        actor_head_dims = actor_head_dims or [128]
        critic_head_dims = critic_head_dims or [128]

        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_num_layers = rnn_num_layers

        self.actor_rnn = nn.GRU(actor_obs_dim, rnn_hidden_dim, rnn_num_layers, batch_first=True)
        self.critic_rnn = nn.GRU(critic_obs_dim, rnn_hidden_dim, rnn_num_layers, batch_first=True)
        self.actor_head = _mlp(rnn_hidden_dim, actor_head_dims, action_dim)
        self.critic_head = _mlp(rnn_hidden_dim, critic_head_dims, 1)
        self.log_std = nn.Parameter(torch.log(torch.full((action_dim,), init_noise_std)))

    def initial_hidden(self, num_envs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.rnn_num_layers, num_envs, self.rnn_hidden_dim)
        return torch.zeros(shape, device=device), torch.zeros(shape, device=device)

    def act(
        self,
        actor_obs: torch.Tensor,
        actor_hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step act. actor_obs: (num_envs, obs_dim). Returns (action, log_prob, next_hidden)."""
        features, next_hidden = self.actor_rnn(actor_obs.unsqueeze(1), actor_hidden)
        mean = self.actor_head(features.squeeze(1))
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, next_hidden

    def value_step(self, critic_obs: torch.Tensor, critic_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, next_hidden = self.critic_rnn(critic_obs.unsqueeze(1), critic_hidden)
        value = self.critic_head(features.squeeze(1)).squeeze(-1)
        return value, next_hidden

    def evaluate_sequence(
        self,
        actor_obs_seq: torch.Tensor,
        critic_obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        actor_hidden0: torch.Tensor,
        critic_hidden0: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll a (num_envs, T, obs_dim) sequence, re-zeroing hidden state wherever `reset_mask` (num_envs, T)
        is True (episode boundaries within the rollout), matching RSL-RL's truncated-BPTT convention.

        Returns (log_prob, entropy, value), each (num_envs, T).
        """
        num_envs, seq_len = actor_obs_seq.shape[0], actor_obs_seq.shape[1]
        actor_h, critic_h = actor_hidden0, critic_hidden0
        actor_feats, critic_feats = [], []
        for t in range(seq_len):
            reset_t = reset_mask[:, t].view(1, num_envs, 1)
            actor_h = actor_h * (~reset_t)
            critic_h = critic_h * (~reset_t)
            a_out, actor_h = self.actor_rnn(actor_obs_seq[:, t : t + 1], actor_h)
            c_out, critic_h = self.critic_rnn(critic_obs_seq[:, t : t + 1], critic_h)
            actor_feats.append(a_out)
            critic_feats.append(c_out)
        actor_feats = torch.cat(actor_feats, dim=1)
        critic_feats = torch.cat(critic_feats, dim=1)

        mean = self.actor_head(actor_feats)
        std = self.log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions_seq).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_head(critic_feats).squeeze(-1)
        return log_prob, entropy, value

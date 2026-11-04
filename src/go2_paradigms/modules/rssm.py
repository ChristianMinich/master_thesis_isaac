"""RSSM -- the world-model core (SPEC.md §6).

    deterministic GRU 256; stochastic 32 categoricals x 32 classes;
    heads: decoder, reward (symlog two-hot), continue

Sizing note from §6: "keep the deterministic state at 256. Larger is slower and the
control rate is the binding constraint" -- this module is meant to run inside a 50Hz
control loop (as C0's auxiliary head, §11), not as an offline-trained planner.

This is the DreamerV3-style RSSM architecture (discrete stochastic latent via
straight-through Gumbel-softmax with a "unimix" floor so no category ever collapses to
exactly zero probability, symlog two-hot reward regression) -- implemented fresh
against the published architecture description, not a port of `NM512/dreamerv3-torch`
(§1 forbids porting; this is also a materially smaller module than that repo's, scoped
to what §11's "auxiliary head, not full Dreamer" shortcut actually needs: a next-step
predictive model, not an imagination-rollout planner).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DETER_DIM = 256
STOCH_CATEGORICALS = 32
STOCH_CLASSES = 32
STOCH_DIM = STOCH_CATEGORICALS * STOCH_CLASSES
UNIMIX = 0.01  # DreamerV3's floor mixed into the categorical distribution so no class fully vanishes


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class TwoHotSymlog(nn.Module):
    """Discrete regression over symlog-transformed bins (DreamerV3's reward-head
    trick) -- more stable to train than raw scalar regression against a reward that can
    span orders of magnitude, and this project's reward (§5.5) is exactly that kind of
    signal (dense tracking terms plus sparse terminal penalties)."""

    def __init__(self, in_dim: int, num_bins: int = 255, low: float = -20.0, high: float = 20.0) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.register_buffer("bins", torch.linspace(low, high, num_bins))
        self.net = nn.Linear(in_dim, num_bins)

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.logits(features), dim=-1)
        return symexp((probs * self.bins).sum(dim=-1))

    def loss(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_symlog = symlog(target).clamp(self.bins[0], self.bins[-1])
        # two-hot encode: split weight between the two nearest bins, exact at the edges
        below = torch.bucketize(target_symlog, self.bins) - 1
        below = below.clamp(0, self.num_bins - 2)
        above = below + 1
        bin_below, bin_above = self.bins[below], self.bins[above]
        weight_above = (target_symlog - bin_below) / (bin_above - bin_below).clamp(min=1e-8)
        weight_below = 1.0 - weight_above

        target_dist = torch.zeros(*target.shape, self.num_bins, device=target.device)
        target_dist.scatter_add_(-1, below.unsqueeze(-1), weight_below.unsqueeze(-1))
        target_dist.scatter_add_(-1, above.unsqueeze(-1), weight_above.unsqueeze(-1))

        log_probs = F.log_softmax(self.logits(features), dim=-1)
        return -(target_dist * log_probs).sum(dim=-1)


class _CategoricalHead(nn.Module):
    """Predicts STOCH_CATEGORICALS independent categorical distributions over
    STOCH_CLASSES each, sampled via straight-through Gumbel-softmax (differentiable
    through the discrete sample, as DreamerV3 requires for backprop through the
    stochastic state)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, STOCH_DIM)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (sample, logits), both shaped (..., STOCH_CATEGORICALS, STOCH_CLASSES)
        for logits and (..., STOCH_DIM) flattened for the sample."""
        logits = self.net(features).view(*features.shape[:-1], STOCH_CATEGORICALS, STOCH_CLASSES)
        uniform = torch.full_like(logits, 1.0 / STOCH_CLASSES)
        probs = (1 - UNIMIX) * F.softmax(logits, dim=-1) + UNIMIX * uniform
        mixed_logits = torch.log(probs.clamp(min=1e-8))
        if self.training:
            sample = F.gumbel_softmax(mixed_logits, tau=1.0, hard=True, dim=-1)
        else:
            sample = F.one_hot(mixed_logits.argmax(dim=-1), STOCH_CLASSES).float()
        return sample.flatten(-2), mixed_logits


class RSSM(nn.Module):
    """One step of the recurrent state-space model.

    `obs_dim` is `wm_encoder`'s dimensionality (§5.3: P + height_scan = 232) -- both the
    posterior's input and the decoder's reconstruction target, matching §0 rule 2
    ("reserved for reconstruction targets, never an actor's input") and §11's "privileged
    state as auxiliary supervision" framing.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256, reward_bins: int = 255) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.gru = nn.GRUCell(STOCH_DIM + action_dim, DETER_DIM)
        self.prior_head = _CategoricalHead(DETER_DIM)
        self.posterior_net = nn.Sequential(nn.Linear(DETER_DIM + obs_dim, hidden_dim), nn.SiLU())
        self.posterior_head = _CategoricalHead(hidden_dim)

        feature_dim = DETER_DIM + STOCH_DIM
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, obs_dim)
        )
        self.reward_head = TwoHotSymlog(feature_dim, num_bins=reward_bins)
        self.continue_head = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def initial_state(self, batch_size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        deter = torch.zeros(batch_size, DETER_DIM, device=device)
        stoch = torch.zeros(batch_size, STOCH_DIM, device=device)
        return deter, stoch

    def observe_step(
        self,
        prev_deter: torch.Tensor,
        prev_stoch: torch.Tensor,
        prev_action: torch.Tensor,
        obs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """One posterior (observed) step -- used both for training (teacher-forced on
        the real rollout) and for driving the auxiliary features fed to the actor."""
        deter = self.gru(torch.cat([prev_stoch, prev_action], dim=-1), prev_deter)
        prior_sample, prior_logits = self.prior_head(deter)
        posterior_features = self.posterior_net(torch.cat([deter, obs], dim=-1))
        posterior_sample, posterior_logits = self.posterior_head(posterior_features)
        return {
            "deter": deter,
            "stoch": posterior_sample,
            "prior_logits": prior_logits,
            "posterior_logits": posterior_logits,
        }

    @staticmethod
    def features(deter: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        return torch.cat([deter, stoch], dim=-1)

    def loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        reward_seq: torch.Tensor,
        continue_seq: torch.Tensor,
        kl_free_bits: float = 1.0,
        kl_scale: float = 1.0,
        recon_scale: float = 1.0,
        reward_scale: float = 1.0,
        continue_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Teacher-forced sequence loss over `(T, B, ...)`-shaped tensors -- `T` real
        rollout steps, `B` parallel envs. Not an imagination rollout (§11's shortcut
        deliberately skips that): every step's posterior is conditioned on the real
        observed `obs_seq`, exactly the "auxiliary supervision" spec describes."""
        T, B = obs_seq.shape[0], obs_seq.shape[1]
        device = obs_seq.device
        deter, stoch = self.initial_state(B, device)
        prev_action = torch.zeros(B, self.action_dim, device=device)

        recon_loss = torch.zeros((), device=device)
        reward_loss = torch.zeros((), device=device)
        continue_loss = torch.zeros((), device=device)
        kl_loss = torch.zeros((), device=device)

        for t in range(T):
            step = self.observe_step(deter, stoch, prev_action, obs_seq[t])
            deter, stoch = step["deter"], step["stoch"]
            feat = self.features(deter, stoch)

            recon = self.decoder(feat)
            recon_loss = recon_loss + F.mse_loss(recon, obs_seq[t])
            reward_loss = reward_loss + self.reward_head.loss(feat, reward_seq[t]).mean()
            continue_logit = self.continue_head(feat).squeeze(-1)
            continue_loss = continue_loss + F.binary_cross_entropy_with_logits(continue_logit, continue_seq[t])

            # KL(posterior || prior), free-bits clamped (DreamerV3: don't push the
            # posterior any closer to the prior than kl_free_bits nats -- prevents the
            # stochastic state from collapsing to a trivial, uninformative posterior).
            post_probs = F.softmax(step["posterior_logits"], dim=-1)
            kl = (post_probs * (F.log_softmax(step["posterior_logits"], dim=-1) - F.log_softmax(step["prior_logits"], dim=-1))).sum(dim=-1)
            kl_loss = kl_loss + kl.mean(dim=0).clamp(min=kl_free_bits).sum()

            prev_action = action_seq[t]

        total = recon_scale * recon_loss + reward_scale * reward_loss + continue_scale * continue_loss + kl_scale * kl_loss
        total = total / T
        logs = {
            "wm_recon_loss": float(recon_loss.detach() / T),
            "wm_reward_loss": float(reward_loss.detach() / T),
            "wm_continue_loss": float(continue_loss.detach() / T),
            "wm_kl_loss": float(kl_loss.detach() / T),
        }
        return total, logs

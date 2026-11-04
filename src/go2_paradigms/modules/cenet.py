"""CENet -- context-aided estimator (SPEC.md §6, DreamWaQ-style).

    history -> beta-VAE: latent z (16) + base_lin_vel (3); decoder reconstructs next proprio

Feeds arm A3 (PPO + CENet, run-matrix "likely winner", §10): the actor never reads the
critic's privileged `base_lin_vel` term directly (§7); instead CENet estimates it (plus
an unsupervised latent capturing whatever else the history predicts) purely from the
robot's own deployable proprioceptive history, and that estimate -- not the ground
truth -- is what agents/ppo_estimator_agent.py concatenates onto the actor's input. An
estimate computed from deployable inputs is itself deployable (§7's concern is raw
privileged sensing, not a learned estimator of it).

Implemented fresh against the DreamWaQ/RMA line of estimator networks (not a port --
this is ~80 lines), matching modules/rssm.py's precedent of small from-scratch modules
over vendoring a whole repo for one component (§1: no legged_gym/Isaac-Gym-era ports).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reshape_history_to_sequence(history_flat: torch.Tensor, term_dims: list[int], history_length: int) -> torch.Tensor:
    """Turn a flat history vector laid out as per-term contiguous blocks
    (`[term0_hist(dim0*T), term1_hist(dim1*T), ...]`, each block itself time-major --
    i.e. `ObservationTermCfg(flatten_history_dim=True)`'s standard `(N, T, dim) ->
    (N, T*dim)` row-major flattening, see env/observations.py's `_add_proprio_terms`)
    into a real `(N, T, sum(term_dims))` per-timestep sequence, for HistoryEncoder's
    GRU mode. This function has no project-specific knowledge of *which* terms these
    are -- callers owning a domain-specific interleaved layout (e.g. policy_blind's
    per-term current+history interleaving) must first split it down to the per-term
    history chunks in this order, matching modules/rssm.py's framework-independence.
    """
    chunks = []
    offset = 0
    for dim in term_dims:
        block = history_flat[..., offset : offset + dim * history_length]
        chunks.append(block.reshape(*block.shape[:-1], history_length, dim))
        offset += dim * history_length
    return torch.cat(chunks, dim=-1)


class HistoryEncoder(nn.Module):
    """§6: "MUST support both GRU and flat-stack modes -- the GRU-vs-history
    comparison is a result, not an implementation detail." `mode="flat"` is a
    parameter-free passthrough (`out_dim` == the flat history input dim, 450 for
    policy_blind); `mode="gru"` runs a `GRU(sum(term_dims), hidden)` over the reshaped
    `(N, T, sum(term_dims))` sequence and returns the final hidden state (`out_dim` ==
    `hidden`, 256 per §6, and per the A3 example config's `history: {type: gru, hidden:
    256}`)."""

    def __init__(self, term_dims: list[int], history_length: int, mode: str = "gru", hidden: int = 256) -> None:
        super().__init__()
        if mode not in ("gru", "flat"):
            raise ValueError(f"unknown HistoryEncoder mode {mode!r}, expected 'gru' or 'flat'")
        self.mode = mode
        self.term_dims = term_dims
        self.history_length = history_length
        flat_dim = sum(term_dims) * history_length
        if mode == "gru":
            self.gru: nn.GRU | None = nn.GRU(input_size=sum(term_dims), hidden_size=hidden, batch_first=True)
            self.out_dim = hidden
        else:
            self.gru = None
            self.out_dim = flat_dim

    def forward(self, history_flat: torch.Tensor) -> torch.Tensor:
        if self.mode == "flat":
            return history_flat
        seq = reshape_history_to_sequence(history_flat, self.term_dims, self.history_length)
        _, h_n = self.gru(seq)
        return h_n[-1]


class CENet(nn.Module):
    """beta-VAE: `history_encoder`'s features -> a shared trunk -> (mu, logvar) for a
    16-dim stochastic latent `z`, plus a deterministic `base_lin_vel` estimate (3-dim)
    off the same trunk features -- these two pieces concatenate to CENet's 19-dim
    output (§6). `decoder(z)` reconstructs the *next* step's proprioceptive core `P`
    (45-dim) -- the self-supervised signal that shapes `z` into something predictive of
    near-future dynamics, exactly DreamWaQ's belief-encoder design.
    """

    def __init__(
        self,
        history_encoder: HistoryEncoder,
        proprio_dim: int = 45,
        latent_dim: int = 16,
        vel_dim: int = 3,
        hidden: int = 128,
        beta: float = 0.01,
    ) -> None:
        super().__init__()
        self.history_encoder = history_encoder
        self.latent_dim = latent_dim
        self.vel_dim = vel_dim
        self.beta = beta
        self.out_dim = latent_dim + vel_dim

        self.trunk = nn.Sequential(
            nn.Linear(history_encoder.out_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU()
        )
        self.mu_head = nn.Linear(hidden, latent_dim)
        self.logvar_head = nn.Linear(hidden, latent_dim)
        self.vel_head = nn.Linear(hidden, vel_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ELU(), nn.Linear(hidden, proprio_dim))

    def _features(self, history: torch.Tensor) -> torch.Tensor:
        return self.trunk(self.history_encoder(history))

    def estimate(self, history: torch.Tensor) -> torch.Tensor:
        """Deterministic 19-dim `(z, base_lin_vel)` estimate for the actor -- uses the
        VAE's mean, not a stochastic sample, since sampling noise on the actor's own
        input would just be an unhelpful extra source of variance at deployment."""
        feat = self._features(history)
        return torch.cat([self.mu_head(feat), self.vel_head(feat)], dim=-1)

    def loss(
        self, history: torch.Tensor, next_proprio_target: torch.Tensor, vel_target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Training-time forward: samples `z` via the reparameterisation trick (so the
        KL term and the decoder see the same stochastic path), regresses
        `base_lin_vel` against the critic's privileged ground truth, and reconstructs
        the next-step proprioceptive core `P`."""
        feat = self._features(history)
        mu = self.mu_head(feat)
        logvar = self.logvar_head(feat)
        vel_est = self.vel_head(feat)

        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        recon = self.decoder(z)

        recon_loss = F.mse_loss(recon, next_proprio_target)
        vel_loss = F.mse_loss(vel_est, vel_target)
        kl_loss = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()

        total = recon_loss + vel_loss + self.beta * kl_loss
        logs = {
            "cenet_recon_loss": float(recon_loss.detach()),
            "cenet_vel_loss": float(vel_loss.detach()),
            "cenet_kl_loss": float(kl_loss.detach()),
        }
        return total, logs

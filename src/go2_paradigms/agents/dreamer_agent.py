"""World-model adapter -- run-matrix arm C0 (§10, "WM, sample-efficiency axis"),
built via §11's own suggested shortcut: "implement the RSSM as a module inside rsl_rl
and train it alongside PPO (privileged state as auxiliary supervision)... avoids all
framework bridging" -- rather than a full Dreamer/TD-MPC2 port (§1 forbids porting
`extreme-parkour`-style code anyway; the same reasoning extends to a from-scratch
imagination-rollout planner within this pass's scope).

`DreamerAgent` subclasses `PPOAgent` rather than duplicating its construction: PPO's
own `RolloutStorage` already retains the *entire* multi-group observation TensorDict
for every step of the current rollout (confirmed by reading
`rsl_rl.storage.rollout_storage.RolloutStorage.__init__` directly -- it builds one
buffer per key in whatever `obs` TensorDict it was constructed with, not just the
actor's own group), so `wm_encoder`'s sequence, the action sequence, and the reward/
done sequence are all sitting in `self.alg.storage` with zero changes needed to
PPOAgent itself. `update()` trains the RSSM on that sequence first (teacher-forced on
the *real* rollout -- an auxiliary predictive loss, not an imagined one, exactly
matching §11's "auxiliary supervision" framing), then calls the normal PPO update.

**Honest scope note, not glossed over**: in this pass, the RSSM's learned features do
NOT yet feed back into the actor's input -- PPOAgent's actor is still sized to and
driven purely by the raw `policy_scan` observation, unchanged from A0. What's real and
verified here is a working auxiliary world-model trained on genuine on-policy rollout
data (reconstruction/reward/continue losses that actually decrease -- see
`tests/go2_paradigms/manual_smoke/smoke_dreamer_agent.py`). Closing the loop -- routing
`[deter, stoch]` into the actor's input alongside the raw observation, the way CENet's
latent augments A3 -- needs the actor's `obs_groups` construction reworked to include a
synthetic RSSM-feature group threaded through every step, which is a real, separate
follow-up (noted in PLAN.md), not done by this pass. Without that wiring, C0 as built
right now measures "how well can an auxiliary model predict this environment from
on-policy data," not yet "does that prediction improve the policy" -- the latter is
what would actually test §14's prediction #2 (WM arm wins on env-steps, loses on
wall-clock). Treat any A0-vs-C0 policy-quality comparison run against this version as
diagnostic only, not a real test of the world-model hypothesis, until that follow-up
lands.
"""

from __future__ import annotations

from pathlib import Path

import torch

from go2_paradigms.agents.ppo_agent import PPOAgent
from go2_paradigms.core.registry import AGENTS
from go2_paradigms.modules.rssm import RSSM


@AGENTS.register("dreamer")
class DreamerAgent(PPOAgent):
    def __init__(
        self,
        *,
        arm_id: str = "C0",
        obs_group: str = "policy_scan",
        critic_group: str = "critic",
        wm_obs_group: str = "wm_encoder",
        env,
        device: str = "cuda:0",
        rssm_lr: float = 3e-4,
        **ppo_kwargs,
    ) -> None:
        super().__init__(
            arm_id=arm_id, obs_group=obs_group, critic_group=critic_group, env=env, device=device, **ppo_kwargs
        )
        self.wm_obs_group = wm_obs_group
        wm_obs_dim = env.get_observations()[wm_obs_group].shape[-1]
        action_dim = env.num_actions

        self.rssm = RSSM(obs_dim=wm_obs_dim, action_dim=action_dim).to(device)
        self.rssm_optimizer = torch.optim.Adam(self.rssm.parameters(), lr=rssm_lr)

    def update(self) -> dict[str, float]:
        # Train the world model on the rollout BEFORE PPO's own update() consumes and
        # clears `self.alg.storage` -- see module docstring for why storage already
        # holds the full wm_encoder/action/reward/done sequence with no PPOAgent changes.
        wm_logs = self._train_world_model()
        ppo_logs = super().update()
        return {**ppo_logs, **wm_logs}

    def _train_world_model(self) -> dict[str, float]:
        storage = self.alg.storage
        self.rssm.train()

        obs_seq = storage.observations[self.wm_obs_group]  # (T, N, wm_obs_dim)
        action_seq = storage.actions  # (T, N, action_dim)
        reward_seq = storage.rewards.squeeze(-1)  # (T, N)
        continue_seq = 1.0 - storage.dones.squeeze(-1).float()  # (T, N)

        loss, logs = self.rssm.loss(obs_seq, action_seq, reward_seq, continue_seq)
        self.rssm_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.rssm_optimizer.step()
        return logs

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = self.alg.save()
        checkpoint["rssm_state_dict"] = self.rssm.state_dict()
        torch.save(checkpoint, path)

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        self.alg.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False}, strict=True)
        if "rssm_state_dict" in checkpoint:
            self.rssm.load_state_dict(checkpoint["rssm_state_dict"])

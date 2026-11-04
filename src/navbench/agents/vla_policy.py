"""VLA-style approach: a single learned, instruction-conditioned policy.

This is NOT a hand-coded control law and NOT a model-based planner -- it is
one small neural network trained end-to-end by behavior cloning (imitation
learning) on (instruction, relative-target-state) -> action pairs, standing
in for a real vision-language-action model's language grounding (per
BENCHMARK_SPEC IV1's "VLA" approach class). No real VLM is available offline
in this session (see PLAN_BENCHMARK.md's own disclosed simplifications), so
the "language" side here is a lightweight bag-of-words encoder built over a
small fixed vocabulary -- a disclosed stand-in for a real language encoder,
not a claim that this is competitive with one.

Two halves live in this module:

* :func:`encode_instruction` / :class:`VLAPolicyNet` -- the text encoder and
  policy network, shared between training and inference so the two can never
  drift apart.
* :class:`VLAPolicyAgent` -- the ``act(perception: SensorPerception) ->
  HighLevelAction`` wrapper matching ``agents.scripted_expert.
  ScriptedExpertAgent``'s interface, used by the live Isaac Sim harness
  (``sim.inspection_env.run_episode``).

Migrated (4 Nov 2026) from the old ground-truth ``act(base_pose,
target_pose)`` contract to the sensor-grounded ``act(perception)`` contract
-- see ``PLAN_BENCHMARK.md``'s "Sensor-grounded perception" section and
``PLAN_BENCHMARK_VLA.md``'s "round 3". The state features below now come only
from ``SensorPerception`` (visible flag + bearing/distance when visible,
zeroed otherwise), never from privileged target geometry.

Training itself (demonstration collection via a pure-Python kinematic proxy
env + the BC training loop) lives in ``agents/train_vla_policy.py`` -- kept
separate so importing this module for live inference never pulls in the
training-only proxy-env code.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch
from torch import nn

from navbench.domain.action import ActionLimits, HighLevelAction
from navbench.domain.semantics import INSTRUCTION_TEMPLATES
from navbench.sim.perception import SensorPerception

DEFAULT_LIMITS = ActionLimits()

KNOWN_CLASSES: tuple[str, ...] = ("fire_extinguisher", "electrical_cabinet", "pressure_gauge")
"""The three Must-priority F1 target categories (``scenes.plant_room``)."""

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "vla_policy_weights.pt"

STATE_DIM = 4
"""[target_visible, clipped_distance/10m, sin(bearing), cos(bearing)] -- see
`_state_features_from_perception`. The last three are zeroed, not fabricated,
when the target isn't visible (matches `SensorPerception`'s own convention);
the leading visible flag is what lets the network tell "not visible" apart
from "visible, dead ahead, zero range" (which would otherwise also read as
all-zero bearing/distance)."""
REG_DIM = 4
"""Regression head outputs: cmd_vx_mps, cmd_vy_mps, cmd_yaw_rate_rps, inspect_trigger."""


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokens, dropping punctuation."""
    return re.findall(r"[a-z]+", text.lower())


def _build_vocab() -> dict[str, int]:
    """Deterministic vocabulary built from every instruction this benchmark's
    templates can produce over the known categories -- no external corpus
    needed, and stable across a training run and every later inference call."""
    tokens: set[str] = set()
    for semantic_class in KNOWN_CLASSES:
        label = semantic_class.replace("_", " ")
        for template in INSTRUCTION_TEMPLATES:
            tokens.update(_tokenize(template.format(object=label)))
    return {tok: i for i, tok in enumerate(sorted(tokens))}


VOCAB: dict[str, int] = _build_vocab()
VOCAB_SIZE = len(VOCAB)


def encode_instruction(text: str) -> torch.Tensor:
    """Bag-of-words count vector over :data:`VOCAB`.

    A genuine (if deliberately lightweight) text encoding -- it reads actual
    instruction words, not a disguised one-hot class index -- standing in for
    a real VLA's language encoder (disclosed simplification, see module
    docstring). Out-of-vocabulary words are silently dropped.
    """
    vec = torch.zeros(VOCAB_SIZE, dtype=torch.float32)
    for tok in _tokenize(text):
        idx = VOCAB.get(tok)
        if idx is not None:
            vec[idx] += 1.0
    return vec


def render_category_instruction(semantic_class: str, paraphrase_id: int = 0) -> tuple[str, int]:
    """Render a category-goal instruction, e.g. ``"Inspect Fire Extinguisher."``

    ``domain.semantics.render_instruction`` requires a specific
    ``instance_id`` (it targets one tagged instance); a BENCHMARK_SPEC
    category goal has no single correct instance, so this renders the same
    :data:`navbench.domain.semantics.INSTRUCTION_TEMPLATES` with the bare
    class name instead -- the only difference is omitting the instance
    number.
    """
    index = int(paraphrase_id) % len(INSTRUCTION_TEMPLATES)
    label = semantic_class.replace("_", " ").title()
    text = INSTRUCTION_TEMPLATES[index].format(object=label)
    return text, index


def _state_features_from_perception(perception: SensorPerception) -> torch.Tensor:
    """Egocentric state features built only from what the Go2 could actually
    perceive this tick -- never from privileged target geometry.

    ``[target_visible, clipped_distance/10m, sin(bearing), cos(bearing)]``.
    The last three are zeroed (not fabricated) when ``perception.
    target_visible`` is False, mirroring ``SensorPerception``'s own "0.0 if
    not visible" convention for ``target_bearing_rad``/``target_distance_m``.
    """
    if not perception.target_visible:
        return torch.zeros(STATE_DIM, dtype=torch.float32)
    distance = perception.target_distance_m
    bearing = perception.target_bearing_rad
    return torch.tensor(
        [1.0, min(distance, 10.0) / 10.0, math.sin(bearing), math.cos(bearing)],
        dtype=torch.float32,
    )


class VLAPolicyNet(nn.Module):
    """Small MLP: [text embedding ; egocentric target state] -> action.

    One learned network, instruction-conditioned on every forward pass --
    not a hand-coded control law and not a planner, per BENCHMARK_SPEC IV1's
    "VLA" approach class. A regression head covers the 4 continuous/
    near-continuous action fields (BC via MSE); a separate classification
    head covers ``terminate_trigger`` (BC via binary cross-entropy), since
    that field is semantically a STOP decision, not a velocity.
    """

    def __init__(
        self, vocab_size: int = VOCAB_SIZE, state_dim: int = STATE_DIM,
        embed_dim: int = 16, hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.text_proj = nn.Linear(vocab_size, embed_dim)
        self.body = nn.Sequential(
            nn.Linear(embed_dim + state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.reg_head = nn.Linear(hidden_dim, REG_DIM)
        self.term_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, text_vec: torch.Tensor, state_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(regression_out[..., 4], terminate_logit[..., 1])``."""
        text_embed = torch.relu(self.text_proj(text_vec))
        hidden = self.body(torch.cat([text_embed, state_vec], dim=-1))
        return self.reg_head(hidden), self.term_head(hidden)


class VLAPolicyAgent:
    """Instruction-conditioned imitation-learning agent.

    Matches ``agents.scripted_expert.ScriptedExpertAgent``'s
    ``act(perception: SensorPerception) -> HighLevelAction`` interface so it
    drops straight into ``sim.inspection_env.run_episode`` unchanged. The
    instruction text is fixed at construction time (the agent re-encodes it
    once, not per tick) -- callers reconstruct a new agent per episode with
    that episode's instruction, as the goal does not change mid-episode.
    """

    def __init__(
        self,
        instruction_text: str,
        checkpoint_path: str | Path | None = None,
        limits: ActionLimits = DEFAULT_LIMITS,
        device: str = "cpu",
    ) -> None:
        self.instruction_text = instruction_text
        self.limits = limits
        self.device = torch.device(device)
        self.net = VLAPolicyNet().to(self.device)
        path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"no trained VLA policy checkpoint at {path} -- run "
                "`agents/train_vla_policy.py` first to produce one"
            )
        state_dict = torch.load(path, map_location=self.device)
        self.net.load_state_dict(state_dict)
        self.net.eval()
        self._text_vec = encode_instruction(instruction_text).to(self.device)

    @torch.no_grad()
    def act(self, perception: SensorPerception) -> HighLevelAction:
        """Return the next high-level command given this tick's sensor perception."""
        state_vec = _state_features_from_perception(perception).to(self.device)
        reg, term_logit = self.net(self._text_vec.unsqueeze(0), state_vec.unsqueeze(0))
        reg = reg.squeeze(0)
        terminate_prob = torch.sigmoid(term_logit).squeeze(0).item()
        action = HighLevelAction(
            cmd_vx_mps=float(reg[0]),
            cmd_vy_mps=float(reg[1]),
            cmd_yaw_rate_rps=float(reg[2]),
            inspect_trigger=float(reg[3]),
            terminate_trigger=float(terminate_prob),
        )
        return action.clipped(self.limits)

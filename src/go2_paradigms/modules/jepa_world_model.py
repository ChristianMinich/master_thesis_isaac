"""JEPA world model: predicts the next observation's embedding, never its pixels.

In the style of LeWorldModel: encoder and action-conditioned predictor are trained together
from scratch, end to end, with a next-embedding loss plus SIGReg, a penalty that keeps the
embeddings distributed like an isotropic Gaussian -- without it the easiest solution is to map
everything to one point. No decoder, target network or pretrained encoder.

What differs from the paper: four sensor encoders instead of one image encoder (the same ones as
`MultimodalWorldModel`, so the two are comparable), a recurrent instead of a transformer
predictor, and supervised motion and fall heads, because this project plans with predicted
motion towards a position rather than towards a goal image.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from go2_paradigms.data.multimodal import ACTION_DIM, INPUT_KEYS
from go2_paradigms.modules.multimodal_world_model import MOTION_SCALE, PlannableModel, build_encoders

EMBED_DIM = 256
MEMORY_DIM = 512
PREDICTION_SCALE = 10.0
SIGREG_SCALE = 1.0
SIGREG_DIRECTIONS = 512


def sigreg(z: torch.Tensor, directions: int = SIGREG_DIRECTIONS) -> torch.Tensor:
    """How far (N, D) samples are from a standard normal: 0 for a perfect match.

    Epps-Pulley test on random 1-D projections: compares the empirical characteristic function
    with the Gaussian one (which is what makes it differentiable everywhere).
    """
    z = z.float()
    basis = F.normalize(torch.randn(z.shape[1], directions, device=z.device), dim=0)
    t = torch.linspace(0.0, 3.0, 17, device=z.device)
    gaussian = torch.exp(-t.square() / 2)
    weights = torch.full_like(t, 2 * 3.0 / 16)
    weights[[0, -1]] /= 2
    with torch.autocast(z.device.type, enabled=False):  # bfloat16 is too coarse for this
        angles = (z @ basis)[..., None] * t
    error = (angles.cos().mean(0) - gaussian).square() + angles.sin().mean(0).square()
    return (error @ (weights * gaussian)).mean() * math.sqrt(len(z))


class JepaWorldModel(PlannableModel):
    kind = "jepa"
    feature_dim = MEMORY_DIM + EMBED_DIM

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.encoders = build_encoders(embed_dim)
        fused = len(INPUT_KEYS) * embed_dim
        # BatchNorm, as in LeWM: a final LayerNorm would fix each embedding's length and fight SIGReg.
        self.project = nn.Sequential(nn.Linear(fused, 1024), nn.BatchNorm1d(1024), nn.SiLU(), nn.Linear(1024, EMBED_DIM))
        self.memory = nn.GRUCell(EMBED_DIM + ACTION_DIM, MEMORY_DIM)
        self.predictor = nn.Sequential(nn.Linear(MEMORY_DIM, 1024), nn.SiLU(), nn.Linear(1024, EMBED_DIM))
        self.build_heads()

    def initial_state(self, batch_size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(batch_size, MEMORY_DIM, device=device), torch.zeros(batch_size, EMBED_DIM, device=device)

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.project(self.encode_sensors(obs))

    def observe_step(self, state, action: torch.Tensor, embedding: torch.Tensor):
        memory, z = state
        return self.memory(torch.cat([z, action], -1), memory), embedding

    def imagine_step(self, state, action: torch.Tensor):
        memory, z = state
        memory = self.memory(torch.cat([z, action], -1), memory)
        return memory, self.predictor(memory)

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        states, z = self.observe(batch, batch["action"])
        features = self.features(states)
        predicted = self.predictor(states[0])
        logs = {
            "prediction": (predicted[1:] - z[1:]).square().mean(),  # frame 0 has nothing to be predicted from
            "sigreg": sigreg(z.flatten(0, 1)),
            "latent_std": z.detach().float().flatten(0, 1).std(0).mean(),  # near 1; near 0 means collapse
        }
        imagined, target = self.imagined_windows(states, batch)
        logs["imagined_prediction"] = (imagined[..., MEMORY_DIM:] - target(z)).square().mean()
        logs |= self.head_losses(features, imagined, target, batch)
        total = PREDICTION_SCALE * (logs["prediction"] + logs["imagined_prediction"]) + SIGREG_SCALE * logs["sigreg"]
        total = total + MOTION_SCALE * (logs["motion"] + logs["imagined_motion"]) + logs["continue"]
        logs["total"] = total
        return total, {k: v.detach() for k, v in logs.items()}

    def architecture(self) -> str:
        return "multimodal JEPA (LeWorldModel-style)"

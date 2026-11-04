"""Deterministic seeding across torch/np/sim (§3).

Two layers:

* `seed_everything` pins the global RNGs once per run -- what train.py/evaluate.py call
  at startup (matches Isaac Lab's own `env_cfg.seed` convention).
* `SeedBundle` derives independent, reproducible sub-seeds for a namespace (e.g. terrain
  geometry vs. domain randomisation vs. an eval suite's command sequence) from one master
  seed, via SHA-256 rather than Python's salted `hash()`, so the derivation is stable
  across processes/platforms. This is what §5.2 leans on to guarantee TRAIN_TERRAINS and
  EVAL_TERRAINS_HELDOUT never share a generator seed even though both derive from the
  same run seed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

_MASK64 = (1 << 64) - 1


def derive_seed(master_seed: int, *components: object) -> int:
    """Deterministic 64-bit sub-seed from a master seed and a namespace path."""
    payload = "|".join([str(int(master_seed)), *(str(c) for c in components)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _MASK64


@dataclass(frozen=True)
class SeedBundle:
    master_seed: int

    def seed_for(self, *components: object) -> int:
        return derive_seed(self.master_seed, *components)

    def child(self, *components: object) -> "SeedBundle":
        return SeedBundle(self.seed_for(*components))


def seed_everything(seed: int) -> None:
    """Pin Python/NumPy/torch global RNGs. Prefer SeedBundle for anything that needs an
    independent stream (terrain, domain randomisation, eval command sequences) -- this
    is only for third-party code that reads global RNG state directly."""
    import random

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed % (2**63))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed % (2**63))
    except ImportError:
        pass

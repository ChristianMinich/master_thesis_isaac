"""Runs an Agent against fixed eval terrains (SPEC.md §8).

MUST NOT import from `agents/` except through the `Agent` protocol (§8) -- this module
only ever calls `agent.act()` and reads `agent.param_count`, both part of
`core.interfaces.Agent`'s structural type, so it never needs to import a concrete
agent class. That's what lets this run against A0 today and B0/C0/D0 later without
this file changing at all.

`env_steps_to_80pct` / `wall_clock_hours` / `gpu_hours` are training-history metrics,
not something a rollout can produce (see eval/probes.py's module docstring) -- pass
them in via `training_metadata` if you have them (e.g. read off a training run's
`progress.jsonl`), otherwise they're recorded as NaN rather than silently omitted, so
`schema.validate()` still sees every key.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from go2_paradigms.core.types import ActionBatch, ObsBatch
from go2_paradigms.eval import schema
from go2_paradigms.eval.probes import build_default_probes

if TYPE_CHECKING:
    from go2_paradigms.core.interfaces import Agent

_TRAINING_HISTORY_KEYS = ("env_steps_to_80pct", "wall_clock_hours", "gpu_hours")


def run_eval(
    agent: "Agent",
    env,
    raw_env,
    obs_group: str,
    num_steps: int,
    training_metadata: dict[str, float] | None = None,
) -> dict[str, object]:
    """`env` is the rsl_rl-wrapped VecEnv (for `.step()`/`.get_observations()`),
    `raw_env` is the underlying `ManagerBasedRLEnv` (for probe access to
    scene/sensors/managers) -- same split PPOAgent itself uses.
    """
    probes = build_default_probes(raw_env)
    obs_batch = ObsBatch(dict(env.get_observations()))
    latencies_ms: list[float] = []

    for _ in range(num_steps):
        t0 = time.perf_counter()
        action_batch: ActionBatch = agent.act(obs_batch, deterministic=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        next_obs_td, _reward, dones, _extras = env.step(action_batch.applied())
        obs_batch = ObsBatch(dict(next_obs_td))

        for probe in probes:
            probe.step(raw_env, action_batch.applied(), dones)

    metrics: dict[str, object] = {}
    for probe in probes:
        metrics.update(probe.compute())

    latency_tensor = torch.tensor(latencies_ms)
    metrics["inference_latency_ms_mean"] = latency_tensor.mean()
    metrics["inference_latency_ms_p99"] = torch.quantile(latency_tensor, 0.99)
    metrics["param_count"] = agent.param_count

    for key in _TRAINING_HISTORY_KEYS:
        metrics[key] = (training_metadata or {}).get(key, float("nan"))

    schema.validate(metrics)
    return metrics

"""A4 (SPEC.md run-matrix: "PPO + symmetry aug", data augmentation) training run --
PLAN.md Phase 6.4 / package C.

Deliberately a standalone script, not an edit to `train_ppo.py`/`ppo_agent.py` in place
(PLAN.md's own instruction for this package, to avoid colliding with whatever else is
touching those files): it builds a plain `PPOAgent` exactly like A0 (same obs_group,
`policy_scan`, since A4 is a data-augmentation variant of the same actor/critic, not a
different architecture -- see `ppo_agent.py`'s own module docstring), then hangs
`modules/symmetry.py`'s `compute_symmetric_states` off `agent.alg.symmetry` *after*
construction. This works because `rsl_rl.algorithms.PPO.update()` reads `self.symmetry`
as a plain dict at call time (confirmed by reading `rsl_rl/algorithms/ppo.py` directly),
not something only resolved inside `__init__` -- the same reasoning `dreamer_agent.py`
already used for reading `PPOAgent.alg.storage` without editing `ppo_agent.py`.

The dict shape below matches exactly what `isaaclab_rl.rsl_rl.RslRlSymmetryCfg.to_dict()`
+ `rsl_rl.extensions.resolve_symmetry_config()` would have produced had `_build_runner_cfg_dict`
been given a `symmetry_cfg` (it isn't, since that would require editing `ppo_agent.py`).

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/train_ppo_symmetry.py [num_iterations] [num_envs] [out_dir]

Logs the same progress.jsonl schema as `train_ppo.py`, plus `symmetry_loss` (rsl_rl logs
it whenever `self.symmetry` is set, even with `use_mirror_loss=False` -- useful as a
pure diagnostic of how non-symmetric the policy's actions currently are, per rsl_rl's own
"use it for logging instead" fallback path).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(
    headless=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit",
)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402
from go2_paradigms.modules.symmetry import compute_symmetric_states  # noqa: E402

ARM_ID = "A4"
OBS_GROUP = "policy_scan"
NUM_STEPS_PER_ENV = 24


def _attach_symmetry(agent: PPOAgent, env: RslRlVecEnvWrapper, *, use_mirror_loss: bool, mirror_loss_coeff: float) -> None:
    if agent.alg.actor.is_recurrent:
        raise ValueError("symmetry augmentation is not supported for recurrent policies (rsl_rl's own restriction)")
    agent.alg.symmetry = {
        "use_data_augmentation": True,
        "use_mirror_loss": use_mirror_loss,
        "mirror_loss_coeff": mirror_loss_coeff,
        "data_augmentation_func": compute_symmetric_states,
        "_env": env,
    }


def main(num_iterations: int, num_envs: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"

    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    print(f"[train] arm={ARM_ID} obs_group={OBS_GROUP} num_envs={num_envs} device={cfg.sim.device}", flush=True)
    t0 = time.time()
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    print(f"[train] env built in {time.time() - t0:.1f}s", flush=True)

    agent = PPOAgent(
        arm_id=ARM_ID,
        obs_group=OBS_GROUP,
        critic_group="critic",
        env=env,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    _attach_symmetry(agent, env, use_mirror_loss=False, mirror_loss_coeff=0.0)
    print(f"[train] PPOAgent {ARM_ID} built, param_count={agent.param_count}, symmetry data-augmentation attached", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(num_envs, device=device)

    with progress_path.open("w") as progress_file:
        for it in range(num_iterations):
            it_start = time.time()
            reward_sum = torch.zeros((), device=device)
            length_at_done: list[float] = []

            for _ in range(NUM_STEPS_PER_ENV):
                action_batch = agent.act(obs_batch, deterministic=False)
                next_obs_td, reward, dones, extras = env.step(action_batch.applied())
                next_obs_batch = ObsBatch(dict(next_obs_td))
                timed_out = extras.get("time_outs", torch.zeros_like(dones))
                transition = Transition(
                    obs=obs_batch,
                    action=action_batch,
                    reward=reward,
                    next_obs=next_obs_batch,
                    done=dones,
                    timed_out=timed_out,
                    extras=extras,
                )
                agent.observe_transition(transition)
                obs_batch = next_obs_batch

                steps_since_reset += 1
                dones_bool = dones.bool()
                if dones_bool.any():
                    length_at_done.extend(steps_since_reset[dones_bool].tolist())
                    steps_since_reset[dones_bool] = 0

                reward_sum += reward.sum()

            losses = agent.update()

            mean_reward = (reward_sum / (num_envs * NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": losses.get("value_loss", losses.get("value", None)),
                "surrogate_loss": losses.get("surrogate_loss", losses.get("surrogate", None)),
                "symmetry_loss": losses.get("symmetry", None),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == num_iterations - 1:
                print(
                    f"[train] it={it:4d} mean_reward/step={mean_reward:+.4f} "
                    f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len_steps:6.1f} "
                    f"mean_terrain_level={mean_terrain_level:.3f} symmetry_loss={record['symmetry_loss']} "
                    f"({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / f"{ARM_ID.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)
    env.close()
    print("[train] DONE", flush=True)


if __name__ == "__main__":
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(f"/tmp/go2_paradigms_train_{ARM_ID.lower()}")
    main(n_iter, n_envs, out)
    simulation_app.close()

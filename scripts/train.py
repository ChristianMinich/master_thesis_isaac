"""Consolidated training CLI (PLAN.md Phase 6.2; SPEC.md §3's `scripts/train.py`).

Generalizes two live-tested, already-working ad hoc scripts into one dispatching CLI:

- `tests/go2_paradigms/manual_smoke/train_ppo.py` (on-policy, iteration-based: collect
  `num_steps_per_env` steps across all envs, then one `agent.update()`) -- used for A0
  (scan) and A1 (blind) in PLAN.md Phase 0.2, and is exactly what A2 (depth) and A4
  (symmetry aug, same PPOAgent class + a future augmentation hook) will also run
  through, since SPEC.md §0 rule 1 says arms differ only in which obs_group they
  subscribe to, never in training machinery.
- `tests/go2_paradigms/manual_smoke/train_fasttd3.py` (off-policy, env-step-based:
  `agent.update()` runs `num_updates` gradient steps every single env step once past
  `learning_starts`) -- used for B0 in PLAN.md Phase 2.5.

Both loops below are transcribed close to verbatim from those two scripts, not
rewritten from scratch -- each already found and fixed a real bug the hard way (PPO's
`steps_since_reset` must be self-tracked rather than read from
`raw_env.episode_length_buf` post-step, since the auto-reset convention zeroes that
buffer before the caller can read the pre-reset length; FastTD3's `discount` argument
to `Critic.projection()` must be a tensor, not a bare float). Re-deriving either bug by
rewriting from scratch would be pure waste.

Run with (see this repo's PLAN.md / environment notes for why `python.sh`, not
`python3`):

    PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh scripts/train.py \\
        --arm A0 --algo ppo --obs-group policy_scan --num-iterations 500 --num-envs 1024

    PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh scripts/train.py \\
        --arm B0 --algo fasttd3 --obs-group policy_scan --num-env-steps 12000 --num-envs 256
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(
    headless=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit",
)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.agents.ppo_estimator_agent import PPOEstimatorAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402

PPO_NUM_STEPS_PER_ENV = 24
PPO_ESTIMATOR_NUM_STEPS_PER_ENV = 48  # A3's own default -- longer obstacle credit horizon, §9
FASTTD3_LOG_EVERY = 50


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out or "unknown"


def _write_metadata(out_dir: Path, args: argparse.Namespace) -> None:
    """Minimal SPEC.md §9 `metadata.json` -- the fields this project has actually
    needed so far (arm/algo/obs_group/env config + the pinned commits), not the full
    resolved-config dump §9 describes; extend here once configs/agent/*.yaml exist for
    every arm and there's a real resolved config object to serialize."""
    metadata = {
        "arm_id": args.arm,
        "algo": args.algo,
        "obs_group": args.obs_group,
        "critic_group": args.critic_group,
        "num_envs": args.num_envs,
        "seed": args.seed,
        "go2_paradigms_commit": _git_commit(REPO_ROOT),
        "isaac_lab_commit": _git_commit(Path("/home/deepspace/Dokumente/dettler/IsaacLab")),
        "wall_clock_start": time.time(),
    }
    if args.algo in ("ppo", "dreamer", "ppo_estimator"):
        metadata["num_iterations"] = args.num_iterations
        metadata["num_steps_per_env"] = PPO_ESTIMATOR_NUM_STEPS_PER_ENV if args.algo == "ppo_estimator" else PPO_NUM_STEPS_PER_ENV
        metadata["num_gradient_updates"] = args.num_iterations  # one PPO.update() call per iteration (§9)
    else:
        metadata["num_env_steps"] = args.num_env_steps
        metadata["buffer_size_per_env"] = args.buffer_size_per_env
        metadata["num_gradient_updates"] = args.num_env_steps  # FastTD3Agent.update() runs once per env-step
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def _build_env(num_envs: int, seed: int):
    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = seed
    t0 = time.time()
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    print(f"[train] env built in {time.time() - t0:.1f}s", flush=True)
    return raw_env, env


def train_ppo(args: argparse.Namespace, out_dir: Path) -> None:
    raw_env, env = _build_env(args.num_envs, args.seed)

    agent = PPOAgent(
        arm_id=args.arm,
        obs_group=args.obs_group,
        critic_group=args.critic_group,
        env=env,
        num_steps_per_env=PPO_NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    print(f"[train] PPOAgent {args.arm} built, param_count={agent.param_count}", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    # Self-tracked, not `raw_env.episode_length_buf` -- see module docstring.
    steps_since_reset = torch.zeros(args.num_envs, device=device)
    total_env_steps = 0
    t_train_start = time.time()

    progress_path = out_dir / "progress.jsonl"
    with progress_path.open("w") as progress_file:
        for it in range(args.num_iterations):
            it_start = time.time()
            reward_sum = torch.zeros((), device=device)
            length_at_done: list[float] = []

            for _ in range(PPO_NUM_STEPS_PER_ENV):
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
                total_env_steps += args.num_envs

            losses = agent.update()

            wall_clock_s = time.time() - t_train_start
            mean_reward = (reward_sum / (args.num_envs * PPO_NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "env_steps_cumulative": total_env_steps,
                "wall_clock_s_cumulative": wall_clock_s,
                "gpu_hours_cumulative": wall_clock_s / 3600.0,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": losses.get("value_loss", losses.get("value", None)),
                "surrogate_loss": losses.get("surrogate_loss", losses.get("surrogate", None)),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == args.num_iterations - 1:
                print(
                    f"[train] it={it:4d} mean_reward/step={mean_reward:+.4f} "
                    f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len_steps:6.1f} "
                    f"mean_terrain_level={mean_terrain_level:.3f} "
                    f"({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / f"{args.arm.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)
    env.close()


def train_dreamer(args: argparse.Namespace, out_dir: Path) -> None:
    """C0 -- identical PPO rollout/update loop to train_ppo(), plus the extra wm_*
    auxiliary-loss logs and the env-steps/wall-clock/GPU-hours triple (SPEC.md §13 --
    never collapsed into one number) that PLAN.md Phase 3.4 established in
    `tests/go2_paradigms/manual_smoke/train_dreamer.py`. Kept as a near-verbatim copy of
    train_ppo() rather than a shared helper, matching this file's own existing precedent
    of duplicating train_ppo/train_fasttd3 over introducing a premature abstraction for
    two call sites."""
    raw_env, env = _build_env(args.num_envs, args.seed)

    agent = DreamerAgent(
        arm_id=args.arm,
        obs_group=args.obs_group,
        critic_group=args.critic_group,
        env=env,
        num_steps_per_env=PPO_NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    print(
        f"[train] DreamerAgent {args.arm} built, param_count={agent.param_count}, "
        f"rssm_param_count={sum(p.numel() for p in agent.rssm.parameters())}",
        flush=True,
    )

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(args.num_envs, device=device)
    total_env_steps = 0
    t_train_start = time.time()

    progress_path = out_dir / "progress.jsonl"
    with progress_path.open("w") as progress_file:
        for it in range(args.num_iterations):
            it_start = time.time()
            reward_sum = torch.zeros((), device=device)
            length_at_done: list[float] = []

            for _ in range(PPO_NUM_STEPS_PER_ENV):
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
                total_env_steps += args.num_envs

            logs = agent.update()

            wall_clock_s = time.time() - t_train_start
            mean_reward = (reward_sum / (args.num_envs * PPO_NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "env_steps_cumulative": total_env_steps,
                "wall_clock_s_cumulative": wall_clock_s,
                "gpu_hours_cumulative": wall_clock_s / 3600.0,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": logs.get("value_loss", logs.get("value", None)),
                "surrogate_loss": logs.get("surrogate_loss", logs.get("surrogate", None)),
                "wm_recon_loss": logs.get("wm_recon_loss"),
                "wm_reward_loss": logs.get("wm_reward_loss"),
                "wm_continue_loss": logs.get("wm_continue_loss"),
                "wm_kl_loss": logs.get("wm_kl_loss"),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == args.num_iterations - 1:
                print(
                    f"[train] it={it:4d} env_steps={total_env_steps:9d} wall_clock={wall_clock_s:7.1f}s "
                    f"mean_reward/step={mean_reward:+.4f} ep_finished={len(length_at_done):4d} "
                    f"mean_ep_len={mean_ep_len_steps:6.1f} mean_terrain_level={mean_terrain_level:.3f} "
                    f"wm_recon={record['wm_recon_loss']:.4f} ({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / f"{args.arm.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)
    env.close()


def train_ppo_estimator(args: argparse.Namespace, out_dir: Path) -> None:
    """A3 -- same PPO rollout/update shape as train_ppo(), but `PPOEstimatorAgent`
    fixes its own obs_group internally (always `policy_blind`, per its own
    docstring's "actor input is not a plain env obs_group" design note) and defaults
    to a longer `num_steps_per_env` (48, not 24) for the obstacle credit horizon.
    `--obs-group` is accepted on the CLI for a consistent invocation shape across
    algos but ignored here -- warn once rather than silently no-op it."""
    if args.obs_group != "policy_blind":
        print(
            f"[train] WARNING: --obs-group={args.obs_group!r} ignored -- PPOEstimatorAgent "
            "always uses policy_blind + its own CENet estimate internally.",
            flush=True,
        )
    raw_env, env = _build_env(args.num_envs, args.seed)

    agent = PPOEstimatorAgent(
        arm_id=args.arm,
        env=env,
        critic_group=args.critic_group,
        num_steps_per_env=PPO_ESTIMATOR_NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    print(f"[train] PPOEstimatorAgent {args.arm} built, param_count={agent.param_count}", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(args.num_envs, device=device)
    total_env_steps = 0
    t_train_start = time.time()

    progress_path = out_dir / "progress.jsonl"
    with progress_path.open("w") as progress_file:
        for it in range(args.num_iterations):
            it_start = time.time()
            reward_sum = torch.zeros((), device=device)
            length_at_done: list[float] = []

            for _ in range(PPO_ESTIMATOR_NUM_STEPS_PER_ENV):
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
                total_env_steps += args.num_envs

            logs = agent.update()

            wall_clock_s = time.time() - t_train_start
            mean_reward = (reward_sum / (args.num_envs * PPO_ESTIMATOR_NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "env_steps_cumulative": total_env_steps,
                "wall_clock_s_cumulative": wall_clock_s,
                "gpu_hours_cumulative": wall_clock_s / 3600.0,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": logs.get("value_loss", logs.get("value", None)),
                "surrogate_loss": logs.get("surrogate_loss", logs.get("surrogate", None)),
                "cenet_recon_loss": logs.get("cenet_recon_loss"),
                "cenet_vel_loss": logs.get("cenet_vel_loss"),
                "cenet_kl_loss": logs.get("cenet_kl_loss"),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == args.num_iterations - 1:
                print(
                    f"[train] it={it:4d} env_steps={total_env_steps:9d} wall_clock={wall_clock_s:7.1f}s "
                    f"mean_reward/step={mean_reward:+.4f} ep_finished={len(length_at_done):4d} "
                    f"mean_ep_len={mean_ep_len_steps:6.1f} mean_terrain_level={mean_terrain_level:.3f} "
                    f"cenet_vel_loss={record['cenet_vel_loss']} ({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / f"{args.arm.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)
    env.close()


def train_fasttd3(args: argparse.Namespace, out_dir: Path) -> None:
    raw_env, env = _build_env(args.num_envs, args.seed)

    agent = FastTD3Agent(
        arm_id=args.arm,
        obs_group=args.obs_group,
        critic_group=args.critic_group,
        env=env,
        device="cuda:0",
        buffer_size=args.buffer_size_per_env,
    )
    print(f"[train-td3] {args.arm} built, param_count={agent.param_count}", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(args.num_envs, device=device)
    t_train_start = time.time()

    progress_path = out_dir / "progress.jsonl"
    with progress_path.open("w") as progress_file:
        reward_window: list[float] = []
        length_at_done: list[float] = []
        for step in range(args.num_env_steps):
            it_start = time.time()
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

            reward_window.append(reward.mean().item())
            steps_since_reset += 1
            dones_bool = dones.bool()
            if dones_bool.any():
                length_at_done.extend(steps_since_reset[dones_bool].tolist())
                steps_since_reset[dones_bool] = 0

            logs = agent.update()

            if step % args.log_every == 0 or step == args.num_env_steps - 1:
                wall_clock_s = time.time() - t_train_start
                mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()
                mean_reward = sum(reward_window) / len(reward_window) if reward_window else float("nan")
                mean_ep_len = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
                record = {
                    "env_step": step,
                    "env_steps_cumulative": (step + 1) * args.num_envs,
                    "wall_clock_s_cumulative": wall_clock_s,
                    "gpu_hours_cumulative": wall_clock_s / 3600.0,
                    "mean_reward_per_step": mean_reward,
                    "episodes_finished": len(length_at_done),
                    "mean_episode_length_steps": mean_ep_len,
                    "mean_terrain_level": mean_terrain_level,
                    "qf_loss": logs.get("qf_loss"),
                    "actor_loss": logs.get("actor_loss"),
                    "step_time_s": time.time() - it_start,
                }
                progress_file.write(json.dumps(record) + "\n")
                progress_file.flush()
                print(
                    f"[train-td3] step={step:6d} mean_reward/step={mean_reward:+.4f} "
                    f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len:6.1f} "
                    f"mean_terrain_level={mean_terrain_level:.3f} qf_loss={logs.get('qf_loss')} "
                    f"({record['step_time_s']:.3f}s/step)",
                    flush=True,
                )
                reward_window = []
                length_at_done = []

    ckpt_path = out_dir / f"{args.arm.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train-td3] saved checkpoint to {ckpt_path}", flush=True)
    env.close()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, help='Run-matrix arm id, e.g. "A0", "A1", "A2", "B0" (SPEC.md §10).')
    parser.add_argument("--algo", required=True, choices=["ppo", "fasttd3", "dreamer", "ppo_estimator"], help="Which training loop to dispatch to.")
    parser.add_argument("--obs-group", required=True, help='Actor observation group, e.g. "policy_scan", "policy_blind".')
    parser.add_argument("--critic-group", default="critic", help="Critic observation group (PPO/FastTD3 both use one).")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None, help="Defaults to /tmp/go2_paradigms_train_<arm>.")
    # PPO-only
    parser.add_argument("--num-iterations", type=int, default=500, help="[ppo] iterations of num_steps_per_env rollout + update.")
    # FastTD3-only
    parser.add_argument("--num-env-steps", type=int, default=12000, help="[fasttd3] total env-steps (agent updates every step past learning_starts).")
    parser.add_argument("--buffer-size-per-env", type=int, default=2000, help="[fasttd3] replay buffer capacity per env.")
    parser.add_argument("--log-every", type=int, default=FASTTD3_LOG_EVERY, help="[fasttd3] progress log/record interval, in env-steps.")
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    out_dir = args.out_dir or Path(f"/tmp/go2_paradigms_train_{args.arm.lower()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_metadata(out_dir, args)

    print(
        f"[train] arm={args.arm} algo={args.algo} obs_group={args.obs_group} "
        f"num_envs={args.num_envs} out_dir={out_dir}",
        flush=True,
    )
    if args.algo == "ppo":
        train_ppo(args, out_dir)
    elif args.algo == "dreamer":
        train_dreamer(args, out_dir)
    elif args.algo == "ppo_estimator":
        train_ppo_estimator(args, out_dir)
    else:
        train_fasttd3(args, out_dir)
    print("[train] DONE", flush=True)


if __name__ == "__main__":
    # argv[1:] because sys.argv[0] is this script's own path.
    main(sys.argv[1:])
    simulation_app.close()

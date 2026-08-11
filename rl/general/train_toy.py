"""Train PPO on the toy door-approach env -- validates the algorithm/reward design
before spending GPU time on the real rl/isaac_lab/ task.

Usage (from the master_thesis_isaac repo root):
    python -m rl.general.train_toy --iterations 500 --num-envs 512
    python -m rl.general.train_toy --recurrent --iterations 500
    tensorboard --logdir rl/general/runs
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import torch

from rl.general.actor_critic import MLPActorCritic, RecurrentActorCritic
from rl.general.door_env_toy import DoorApproachEnvToy, DoorEnvConfig
from rl.general.ppo import PPO, PPOConfig, RolloutBuffer
from rl.general.ppo_recurrent import RecurrentPPO

RUNS_ROOT = Path(__file__).parent / "runs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PPO on the toy door-approach environment")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--num-steps-per-env", type=int, default=24)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--recurrent", action="store_true", help="Use the GRU actor-critic instead of the MLP one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--checkpoint", default=None, help="Resume from this checkpoint path")
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=5)
    return p.parse_args()


def make_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=str(log_dir))
    except ImportError:
        print(f"[train_toy] tensorboard not installed; metrics will only be printed to stdout ({log_dir})")
        return None


class EpisodeTracker:
    """Accumulates per-env return/path-length since last reset; reports rolling stats over finished episodes."""

    def __init__(self, num_envs: int, device: torch.device, window: int = 200) -> None:
        self.device = device
        self.ep_return = torch.zeros(num_envs, device=device)
        self.ep_length = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_path_length = torch.zeros(num_envs, device=device)
        self.window = window
        self.returns = collections.deque(maxlen=window)
        self.lengths = collections.deque(maxlen=window)
        self.path_lengths = collections.deque(maxlen=window)
        self.successes = collections.deque(maxlen=window)
        self.collisions = collections.deque(maxlen=window)
        self.timeouts = collections.deque(maxlen=window)
        self.time_to_goal = collections.deque(maxlen=window)
        self.final_pos_error = collections.deque(maxlen=window)
        self.final_yaw_error = collections.deque(maxlen=window)

    def step(self, reward, lin_speed_times_dt, terminated, truncated, info) -> None:
        self.ep_return += reward
        self.ep_length += 1
        self.ep_path_length += lin_speed_times_dt

        done = terminated | truncated
        done_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
        for i in done_idx.tolist():
            self.returns.append(self.ep_return[i].item())
            self.lengths.append(self.ep_length[i].item())
            self.path_lengths.append(self.ep_path_length[i].item())
            self.successes.append(bool(info["success"][i].item()))
            self.collisions.append(bool(info["collision"][i].item()))
            self.timeouts.append(bool(info["timeout"][i].item()))
            self.final_pos_error.append(info["pos_error"][i].item())
            self.final_yaw_error.append(info["yaw_error"][i].item())
            if info["success"][i]:
                self.time_to_goal.append(self.ep_length[i].item())
            self.ep_return[i] = 0.0
            self.ep_length[i] = 0
            self.ep_path_length[i] = 0.0

    def summary(self) -> dict[str, float]:
        def mean(dq):
            return sum(dq) / len(dq) if dq else float("nan")

        return {
            "episode/return": mean(self.returns),
            "episode/length": mean(self.lengths),
            "episode/path_length": mean(self.path_lengths),
            "episode/success_rate": mean(self.successes),
            "episode/collision_rate": mean(self.collisions),
            "episode/timeout_rate": mean(self.timeouts),
            "episode/time_to_goal": mean(self.time_to_goal),
            "episode/final_pos_error": mean(self.final_pos_error),
            "episode/final_yaw_error": mean(self.final_yaw_error),
        }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S") + ("_recurrent" if args.recurrent else "_mlp")
    log_dir = RUNS_ROOT / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = make_writer(log_dir)

    env_cfg = DoorEnvConfig(num_envs=args.num_envs, device=args.device)
    env = DoorApproachEnvToy(env_cfg)

    ppo_cfg = PPOConfig(
        num_envs=args.num_envs,
        num_steps_per_env=args.num_steps_per_env,
        device=args.device,
    )

    if args.recurrent:
        policy = RecurrentActorCritic(env.actor_obs_dim, env.critic_obs_dim, env.action_dim)
        algo = RecurrentPPO(policy, ppo_cfg)
        actor_hidden = policy.initial_hidden(args.num_envs, torch.device(args.device))[0]
        critic_hidden = policy.initial_hidden(args.num_envs, torch.device(args.device))[0]
    else:
        policy = MLPActorCritic(env.actor_obs_dim, env.critic_obs_dim, env.action_dim)
        algo = PPO(policy, ppo_cfg)

    if args.checkpoint:
        algo.load(args.checkpoint)
        print(f"[train_toy] resumed from {args.checkpoint}")

    buffer = RolloutBuffer(ppo_cfg, env.actor_obs_dim, env.critic_obs_dim, env.action_dim)
    tracker = EpisodeTracker(args.num_envs, torch.device(args.device))

    obs = env._get_obs(*env.target_pose(), env.prev_distance)

    global_step = 0
    for it in range(1, args.iterations + 1):
        for t in range(args.num_steps_per_env):
            if args.recurrent:
                with torch.no_grad():
                    action, log_prob, actor_hidden = policy.act(obs["actor"], actor_hidden)
                    value, critic_hidden = policy.value_step(obs["critic"], critic_hidden)
            else:
                action, log_prob, value = algo.act(obs["actor"], obs["critic"])

            next_obs, reward, terminated, truncated, info = env.step(action)
            time_outs = truncated.float()
            dones = (terminated | truncated).float()

            buffer.add(obs["actor"], obs["critic"], action, reward, dones, time_outs, value, log_prob)
            tracker.step(reward, env.vel_body[:, :2].norm(dim=-1) * env_cfg.dt, terminated, truncated, info)

            if args.recurrent:
                reset_ids = torch.nonzero(dones.bool(), as_tuple=False).squeeze(-1)
                if reset_ids.numel() > 0:
                    actor_hidden[:, reset_ids] = 0.0
                    critic_hidden[:, reset_ids] = 0.0

            obs = next_obs
            global_step += args.num_envs

        with torch.no_grad():
            if args.recurrent:
                last_value, _ = policy.value_step(obs["critic"], critic_hidden)
            else:
                last_value = policy.value(obs["critic"])
        buffer.compute_returns(last_value)

        if args.recurrent:
            stats = algo.update(buffer, actor_hidden.detach(), critic_hidden.detach())
        else:
            stats = algo.update(buffer)

        if it % args.log_interval == 0 or it == args.iterations:
            ep_stats = tracker.summary()
            all_stats = {**stats, **ep_stats}
            print(
                f"[iter {it:5d}] step={global_step:9d} "
                f"return={ep_stats['episode/return']:.2f} "
                f"success={ep_stats['episode/success_rate']:.2f} "
                f"collision={ep_stats['episode/collision_rate']:.2f} "
                f"timeout={ep_stats['episode/timeout_rate']:.2f} "
                f"pos_err={ep_stats['episode/final_pos_error']:.3f} "
                f"policy_loss={stats['policy_loss']:.4f} value_loss={stats['value_loss']:.4f}"
            )
            if writer is not None:
                for k, v in all_stats.items():
                    if v == v:  # skip NaN (no episodes finished yet)
                        writer.add_scalar(k, v, global_step)

        if it % args.save_interval == 0 or it == args.iterations:
            ckpt_path = log_dir / f"checkpoint_{it}.pt"
            algo.save(str(ckpt_path))
            print(f"[train_toy] saved {ckpt_path}")

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()

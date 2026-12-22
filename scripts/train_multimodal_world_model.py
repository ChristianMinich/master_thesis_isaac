"""Train the multimodal world model (RGB, depth, LiDAR, proprioception) on recorded rollouts.

    python scripts/train_multimodal_world_model.py --scene terrain_course

Reads every completed episode recorded by `isaac_unitree_starter/world_model_rollout.py` for
the given scene(s), holds out whole episodes for validation, and writes
`runs/multimodal_world_model/<scene>/model.pt` (best validation error of motion predicted ahead). No Isaac Sim needed.

TensorBoard (`tensorboard --logdir runs/multimodal_world_model`):
  train/*, val/*       every loss term
  open_loop/*          error when predicting ahead with no observations, per horizon, next to a
                       "nothing changes" baseline -- the number that says whether it is a useful model
  images/*             real | reconstructed | imagined frames
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from go2_paradigms.data.multimodal import MODEL_HZ, find_sessions, load_session, motion_between_frames  # noqa: E402
from go2_paradigms.modules.multimodal_world_model import (  # noqa: E402
    IMAGE_KEYS,
    IMAGINE_STEPS,
    integrate_motion,
    model_class,
    to_model_inputs,
)

CONTEXT_STEPS = 10
OPEN_LOOP_STEPS = 20
BATCH_KEYS = ("rgb", "depth", "lidar", "proprio", "base_velocity", "action", "motion", "continue")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", nargs="+", default=["terrain_course"], help="one or more recorded scenes to train on")
    p.add_argument("--model", choices=("rssm", "jepa"), default="rssm", help="DreamerV3-style (reconstructs) or JEPA (does not)")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "episodes" / "world_model")
    p.add_argument("--run-name", default=None, help="default: the scene name(s), plus _jepa for a JEPA")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--sequence-length", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--workers", type=int, default=8, help="processes for the first-time session preprocessing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class SequenceSampler:
    """Uniform random windows over episodes, held on the training device.

    Windows may start before an episode's first frame would allow; those are left-aligned, so
    every episode must have at least `length` frames (shorter ones are dropped and reported).
    """

    def __init__(self, episodes: list[dict[str, np.ndarray]], length: int, device: str) -> None:
        self.length, self.device = length, device
        self.data = {k: torch.as_tensor(np.concatenate([e[k] for e in episodes]), device=device) for k in BATCH_KEYS}
        starts, offset = [], 0
        for episode in episodes:
            n = len(episode["reward"])
            starts.append(np.arange(offset, offset + n - length + 1))
            offset += n
        self.starts = np.concatenate(starts)
        # The rare terminal frames sit only in each episode's last window; oversample those.
        self.last_starts = np.array([s[-1] for s in starts])

    def batch(self, size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        starts = rng.choice(self.starts, size)
        terminal = rng.random(size) < 0.1
        starts[terminal] = rng.choice(self.last_starts, terminal.sum())
        index = torch.as_tensor(starts[None, :] + np.arange(self.length)[:, None], device=self.device)
        return to_model_inputs({k: v[index] for k, v in self.data.items()})


def load_episodes(args: argparse.Namespace) -> list[dict[str, np.ndarray]]:
    sessions = [s for scene in args.scene for s in find_sessions(args.data_dir / scene)]
    if not sessions:
        raise SystemExit(
            f"no recorded episodes under {args.data_dir} for {args.scene} -- record some first:\n"
            f"  python isaac_unitree_starter/world_model_rollout.py --scene {args.scene[0]} --headless --episodes 20"
        )
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(load_session, sessions))
    for episode in episodes:
        episode["motion"] = motion_between_frames(episode["xy"], episode["yaw"])
    needed = max(args.sequence_length, CONTEXT_STEPS + OPEN_LOOP_STEPS)
    usable = [e for e in episodes if len(e["reward"]) >= needed]
    frames = sum(len(e["reward"]) for e in usable)
    print(
        f">>> [train_wm] {len(usable)}/{len(sessions)} episodes usable (>= {needed} frames), "
        f"{frames} frames = {frames / MODEL_HZ / 60:.1f} min",
        flush=True,
    )
    if len(usable) < 2:
        raise SystemExit("need at least two usable episodes (one for validation) -- record more")
    return usable


@torch.no_grad()
def validation_losses(model, sampler, batch_size: int) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(0)  # the same windows every time, so the curve is comparable
    logs = [model.loss(sampler.batch(batch_size, rng))[1] for _ in range(8)]
    model.train()
    return {k: float(torch.stack([log[k] for log in logs]).mean()) for k in logs[0]}


@torch.no_grad()
def open_loop(model, sampler, windows: int = 128) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor]]:
    """Watch CONTEXT_STEPS frames, then predict OPEN_LOOP_STEPS from commands alone.

    Returns per-horizon RMSE for the model and for persistence (repeat the last seen frame),
    plus image strips for one window.
    """
    model.eval()
    batch = sampler.batch(windows, np.random.default_rng(1))
    context = {k: v[:CONTEXT_STEPS] for k, v in batch.items()}
    future = {k: v[CONTEXT_STEPS : CONTEXT_STEPS + OPEN_LOOP_STEPS] for k, v in batch.items()}
    states, _ = model.observe(context, context["action"])
    features = model.imagine(tuple(part[-1] for part in states), future["action"])
    reconstructs = model.kind == "rssm"
    predicted = model.decode(features) if reconstructs else {}
    predicted["motion"] = model.motion(features, future["action"])

    errors: dict[str, np.ndarray] = {}
    for key in (*IMAGE_KEYS, "base_velocity", "motion") if reconstructs else ("motion",):
        def rmse(guess: torch.Tensor) -> np.ndarray:
            error = (guess - future[key]).square()
            return error.reshape(OPEN_LOOP_STEPS, -1).mean(-1).sqrt().cpu().numpy()

        errors[f"{key}/model"] = rmse(predicted[key])
        errors[f"{key}/persistence"] = rmse(context[key][-1:].expand_as(future[key]))

    # Where the robot ends up, against assuming it does exactly what it is told.
    true_position, _ = integrate_motion(future["motion"])
    for name, motion in (("model", predicted["motion"]), ("command", future["action"])):
        miss = integrate_motion(motion)[0] - true_position
        errors[f"position/{name}"] = miss.square().sum(-1).mean(-1).sqrt().cpu().numpy()

    strips: dict[str, torch.Tensor] = {}
    if not reconstructs:
        # A JEPA has no pictures to show; its counterpart is the error in embedding space.
        embedding = model.observe(batch, batch["action"])[1]
        target = embedding[CONTEXT_STEPS : CONTEXT_STEPS + OPEN_LOOP_STEPS]
        for name, guess in (("model", features[..., -target.shape[-1] :]), ("persistence", embedding[CONTEXT_STEPS - 1])):
            errors[f"embedding/{name}"] = (guess - target).square().mean((1, 2)).sqrt().cpu().numpy()
        model.train()
        return errors, strips

    shown = list(range(0, OPEN_LOOP_STEPS, 3))
    posterior, _ = model.observe(batch, batch["action"])
    recon = model.decode(model.features(posterior)[CONTEXT_STEPS:][:, :1])
    for key in IMAGE_KEYS:
        rows = [torch.cat(list(x[shown, 0]), dim=-1) for x in (future[key], recon[key], predicted[key])]
        strip = torch.cat(rows, dim=-2) + (0.5 if key == "rgb" else 0.0)
        strips[key] = strip.clamp(0, 1).cpu()
    model.train()
    return errors, strips


def main() -> None:
    from torch.utils.tensorboard import SummaryWriter

    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    episodes = load_episodes(args)
    order = rng.permutation(len(episodes))
    n_val = max(1, round(args.val_fraction * len(episodes)))
    window = max(args.sequence_length, CONTEXT_STEPS + OPEN_LOOP_STEPS)
    val = SequenceSampler([episodes[i] for i in order[:n_val]], window, args.device)
    train = SequenceSampler([episodes[i] for i in order[n_val:]], args.sequence_length, args.device)

    run_dir = REPO_ROOT / "runs" / "multimodal_world_model" / (args.run_name or "+".join(args.scene) + ("_jepa" if args.model == "jepa" else ""))
    writer = SummaryWriter(log_dir=str(run_dir / "tb" / f"train_{time.strftime('%Y%m%d_%H%M%S')}"))
    writer.add_text("config", f"```json\n{json.dumps(vars(args), default=str, indent=2)}\n```")

    # The planner may only use commands the model has seen; percentiles ignore the odd outlier.
    commands = np.concatenate([e["action"] for e in episodes])
    action_low, action_high = (np.percentile(commands, q, axis=0).round(3).tolist() for q in (1, 99))
    print(f">>> [train_wm] command range in the data: {action_low} to {action_high}", flush=True)

    model = model_class(args.model)().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f">>> [train_wm] {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {args.device}", flush=True)

    best, started = float("inf"), time.time()
    amp = args.device.startswith("cuda")
    for step in range(1, args.steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, logs = model.loss(train.batch(args.batch_size, rng))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient at step {step}: { {k: float(v) for k, v in logs.items()} }")

        if step % 50 == 0:
            for key, value in logs.items():
                writer.add_scalar(f"train/{key}", float(value), step)
            writer.add_scalar("train/grad_norm", float(grad_norm), step)
            writer.add_scalar("train/steps_per_s", step / (time.time() - started), step)

        if step % args.eval_interval == 0 or step == args.steps:
            losses = validation_losses(model, val, args.batch_size)
            for key, value in losses.items():
                writer.add_scalar(f"val/{key}", value, step)
            errors, strips = open_loop(model, val)
            for key, curve in errors.items():
                for horizon in (5, 10, IMAGINE_STEPS, 20):
                    writer.add_scalar(f"open_loop/{key}_{horizon / MODEL_HZ:.1f}s", curve[horizon - 1], step)
            for key, strip in strips.items():
                writer.add_image(f"images/{key}_real-recon-imagined", strip, step)
            writer.flush()
            if losses["imagined_motion"] < best:  # what the planner relies on; the total is mostly pixels
                best = losses["imagined_motion"]
                model.save(
                    run_dir / "model.pt", step=step, val_imagined_motion=best, scenes=args.scene,
                    action_low=action_low, action_high=action_high,
                )
            print(
                f">>> [train_wm] step {step}/{args.steps} train={float(logs['total']):.1f} val={losses['total']:.1f} "
                + (f"kl={losses['kl']:.1f}" if "kl" in losses else f"latent std={losses['latent_std']:.2f}")
                + " | 1 s ahead, model vs persistence: "
                + ", ".join(
                    f"{k} {errors[f'{k}/model'][9]:.3f}/{errors[f'{k}/persistence'][9]:.3f}"
                    for k in (*IMAGE_KEYS, "base_velocity", "motion", "embedding")
                    if f"{k}/model" in errors
                )
                + f" | position error after 1.5 s: model {errors['position/model'][IMAGINE_STEPS - 1]:.3f} m, "
                f"command {errors['position/command'][IMAGINE_STEPS - 1]:.3f} m",
                flush=True,
            )
    writer.close()
    print(f">>> [train_wm] done in {time.time() - started:.0f}s, best val imagined motion={best:.4f}, saved {run_dir / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()

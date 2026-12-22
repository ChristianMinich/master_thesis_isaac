"""Fine-tune SmolVLA (lerobot/smolvla_base, 450M) on prompt demonstrations of the Go2.

Runs in its own environment, not Isaac's:

    F:/isaac6/vla-env/Scripts/python.exe scripts/train_smolvla.py --scene vr_lab --data-dir F:/isaac6/recordings/vla

Demonstrations come from `world_model_rollout.py --driver seek --random-prompts train --perturb`.
Input: one camera image, the prompt, and the gravity direction (the robot's tilt). Output: the
next CHUNK velocity commands [vx, vy, wz] at 10 Hz. No goal position, map or pose is given.
Saves the best model on held-out episodes to runs/vla/<scene>/, with TensorBoard logs in tb/.
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HOME", "F:/isaac6/hf-cache")

import cv2
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from torch.utils.tensorboard import SummaryWriter

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = "lerobot/smolvla_base"
CAMERA, STATE, ACTION = "observation.images.camera1", "observation.state", "action"
CHUNK, REPLAN = 20, 5  # predict 2 s, act on the first 0.5 s
FRAME_TICKS = 5
IMAGE_WIDTH = 512

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--scene", default="vr_lab")
parser.add_argument("--data-dir", type=Path, default=Path("F:/isaac6/recordings/vla"))
parser.add_argument("--steps", type=int, default=6000)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--eval-interval", type=int, default=500)
parser.add_argument("--expert-only", action="store_true", help="train only the action expert, not the language-vision layers")
parser.add_argument("--run-name", default=None)
args = parser.parse_args()


def gravity(row) -> list[float]:
    w, x, y, z = (float(row[f"base_quat_{k}"]) for k in "wxyz")
    return [-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))]


def load_episode(folder: Path):
    """(images, states, actions, prompt) of one successful demonstration, else None."""
    import csv

    episode = json.loads((folder / "episode.json").read_text())
    if episode["outcome"] != "goal" or "wanted_commands" not in episode:
        return None
    wanted = {int(k): v for k, v in episode["wanted_commands"].items()}
    images, states, actions = [], [], []
    with open(folder / "telemetry.csv", newline="") as f:
        for row in csv.DictReader(f):
            tick = int(row["step"])
            if tick not in wanted or not row["rgb_file"]:
                continue
            image = cv2.imread(str(folder / "rgb" / Path(row["rgb_file"]).name))
            height = round(image.shape[0] * IMAGE_WIDTH / image.shape[1])
            image = cv2.resize(image, (IMAGE_WIDTH, height), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            states.append(gravity(row))
            actions.append(wanted[tick])
    if len(images) < CHUNK:
        return None
    return np.stack(images), np.array(states, np.float32), np.array(actions, np.float32), episode["prompt"]


class Demonstrations:
    def __init__(self, episodes) -> None:
        self.episodes = episodes
        self.index = [(e, t) for e, ep in enumerate(episodes) for t in range(len(ep[0]))]

    def batch(self, picks) -> dict:
        images, states, actions, padded, prompts = [], [], [], [], []
        for pick in picks:
            e, t = self.index[pick]
            image, state, action, prompt = self.episodes[e]
            steps = np.arange(t, t + CHUNK)
            images.append(image[t])
            states.append(state[t])
            actions.append(action[np.minimum(steps, len(action) - 1)])
            padded.append(np.zeros(CHUNK, bool))  # an episode ends standing still, so holding its last command is right
            prompts.append(prompt)
        return {
            CAMERA: torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0,
            STATE: torch.from_numpy(np.stack(states)),
            ACTION: torch.from_numpy(np.stack(actions)),
            "action_is_pad": torch.from_numpy(np.stack(padded)),
            "task": prompts,
        }


def main() -> None:
    folders = sorted(p.parent for p in (args.data_dir / args.scene).glob("*/session_*/episode.json"))
    with ThreadPoolExecutor(12) as pool:
        episodes = [e for e in pool.map(load_episode, folders) if e is not None]
    if len(episodes) < 10:
        raise SystemExit(f"only {len(episodes)} usable demonstrations in {args.data_dir / args.scene}")
    order = np.random.default_rng(0).permutation(len(episodes))
    held_out = max(2, len(episodes) // 10)
    val, train = (Demonstrations([episodes[i] for i in part]) for part in (order[:held_out], order[held_out:]))
    actions = np.concatenate([e[2] for e in train.episodes])
    states = np.concatenate([e[1] for e in train.episodes])
    print(f">>> [vla] {len(episodes)} demonstrations, {len(train.index)} training frames, {len(val.index)} held out", flush=True)

    config = SmolVLAConfig.from_pretrained(BASE)
    config.chunk_size, config.n_action_steps = CHUNK, REPLAN
    config.freeze_vision_encoder, config.train_expert_only = True, args.expert_only
    height, width = train.episodes[0][0].shape[1:3]
    config.input_features = {
        CAMERA: PolicyFeature(FeatureType.VISUAL, (3, height, width)), STATE: PolicyFeature(FeatureType.STATE, (3,))
    }
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (3,))}
    config.device = "cuda"
    policy = SmolVLAPolicy.from_pretrained(BASE, config=config).to("cuda")
    # 0.05 floor: vy is always zero in the demonstrations and must not be divided by zero
    stats = {
        key: {"mean": values.mean(0).tolist(), "std": np.maximum(values.std(0), 0.05).tolist()}
        for key, values in ((STATE, states), (ACTION, actions))
    }
    preprocess, postprocess = make_smolvla_pre_post_processors(
        config, {k: {n: torch.tensor(v) for n, v in s.items()} for k, s in stats.items()}
    )
    parameters = [p for p in policy.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters) / 1e6
    print(f">>> [vla] training {count:.0f}M of {sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M parameters", flush=True)

    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-6, fused=True)
    warmup = min(300, args.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    )
    out = REPO_ROOT / "runs" / "vla" / (args.run_name or args.scene)
    writer = SummaryWriter(str(out / "tb" / f"train_{datetime.now():%Y%m%d_%H%M%S}"))
    info = {
        "name": f"SmolVLA 450M (vision-language-action), fine-tuned on {len(train.episodes)} demonstrations",
        "scene": args.scene, "stats": stats, "demonstrations": len(train.episodes),
        "action_low": actions.min(0).tolist(), "action_high": actions.max(0).tolist(),
    }

    val_picks = np.random.default_rng(1).choice(len(val.index), min(192, len(val.index)), replace=False)

    @torch.no_grad()
    def evaluate(shuffle_prompts: bool = False) -> np.ndarray:
        """Mean absolute command error per axis over the part of the chunk that gets executed."""
        policy.eval()
        errors = []
        torch.manual_seed(0)
        for part in np.array_split(val_picks, max(1, len(val_picks) // 32)):
            batch = val.batch(part)
            target = batch.pop(ACTION)
            if shuffle_prompts:
                batch["task"] = batch["task"][1:] + batch["task"][:1]
            with torch.autocast("cuda", torch.bfloat16):
                chunk = policy.predict_action_chunk(preprocess(batch))
            errors.append((postprocess(chunk.float()).cpu() - target)[:, :REPLAN].abs().mean(1).numpy())
        policy.train()
        return np.concatenate(errors).mean(0)

    baseline = np.abs(np.concatenate([e[2] for e in val.episodes]) - actions.mean(0)).mean(0)
    print(f">>> [vla] always sending the mean command would err by vx {baseline[0]:.3f}, wz {baseline[2]:.3f}", flush=True)

    rng, best, started = np.random.default_rng(2), math.inf, time.time()
    policy.train()
    with ThreadPoolExecutor(4) as pool:
        def draw():
            return pool.submit(train.batch, rng.choice(len(train.index), args.batch_size))

        queue = [draw() for _ in range(6)]
        for step in range(1, args.steps + 1):
            batch = preprocess(queue.pop(0).result())
            queue.append(draw())
            with torch.autocast("cuda", torch.bfloat16):
                loss, _ = policy.forward(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 10.0)
            optimizer.step()
            schedule.step()
            if step % 25 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/grad_norm", float(norm), step)
                writer.add_scalar("train/lr", schedule.get_last_lr()[0], step)
            if step % args.eval_interval == 0 or step == args.steps:
                error, blind = evaluate(), evaluate(shuffle_prompts=True)
                for axis, value, other in zip(("vx", "vy", "wz"), error, blind):
                    writer.add_scalar(f"val/error_{axis}", value, step)
                    writer.add_scalar(f"val_wrong_prompt/error_{axis}", other, step)
                writer.flush()
                score = float(error[0] + error[2])
                print(
                    f">>> [vla] step {step}/{args.steps} loss={loss.item():.4f} | held-out error vx {error[0]:.3f} wz {error[2]:.3f}"
                    f" | with a wrong prompt vx {blind[0]:.3f} wz {blind[2]:.3f} | {time.time() - started:.0f}s", flush=True,
                )
                if score < best:
                    best = score
                    policy.save_pretrained(out)
                    (out / "vla.json").write_text(json.dumps(info | {"step": step, "val_error": error.tolist()}, indent=2))
    writer.close()
    print(f">>> [vla] done in {time.time() - started:.0f}s, best held-out error {best:.3f}, saved {out}", flush=True)


if __name__ == "__main__":
    main()

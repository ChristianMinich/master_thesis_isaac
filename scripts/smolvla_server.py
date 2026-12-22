"""Serves a fine-tuned SmolVLA to the simulator; started by isaac_unitree_starter/vla_client.py."""

import argparse
import json
import os
from multiprocessing.connection import Client
from pathlib import Path

os.environ.setdefault("HF_HOME", "F:/isaac6/hf-cache")

import numpy as np
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--port", type=int, required=True)
args = parser.parse_args()

info = json.loads((args.checkpoint / "vla.json").read_text())
policy = SmolVLAPolicy.from_pretrained(args.checkpoint).to("cuda").eval()
stats = {k: {n: torch.tensor(v) for n, v in s.items()} for k, s in info["stats"].items()}
preprocess, postprocess = make_smolvla_pre_post_processors(policy.config, stats)
low, high = np.array(info["action_low"]), np.array(info["action_high"])

prompt = ""
with Client(("127.0.0.1", args.port), authkey=bytes.fromhex(os.environ["VLA_KEY"])) as connection:
    connection.send(info["name"])
    while True:
        try:
            message = connection.recv()
        except (EOFError, ConnectionError):
            break
        if message[0] == "reset":
            prompt = message[1]
            torch.manual_seed(0)  # actions are sampled: same start, same run
            policy.reset()
            connection.send(True)
            continue
        _, shape, pixels, state = message
        image = torch.frombuffer(bytearray(pixels), dtype=torch.uint8).view(shape).permute(2, 0, 1).float() / 255.0
        batch = preprocess({"observation.images.camera1": image, "observation.state": torch.tensor(state), "task": prompt})
        with torch.autocast("cuda", torch.bfloat16):
            action = policy.select_action(batch)
        action = postprocess(action.float()).squeeze(0).numpy()
        connection.send([float(v) for v in np.clip(action, low, high)])

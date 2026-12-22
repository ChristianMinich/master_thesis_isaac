"""NVIDIA's published rough-terrain Go2 gait, as a drop-in for Go2FlatTerrainPolicy.

The bundled flat-terrain policy cannot cross TerrainCourseScene: it stalls at the 4 cm
threshold. This loads Isaac Lab's pretrained `Isaac-Velocity-Rough-Unitree-Go2-v0`
checkpoint from the same asset server. The 5.1 release is pinned deliberately: measured on
this course, it walks at ~0.37 m base height and clears the 12 cm beam, while the 6.0 one
crouches at ~0.15 m and stalls there. Same 48-dim proprioceptive observation, joint
order, PD gains and action scale as the flat policy, plus a 187-ray height scan.
"""

from __future__ import annotations

import io
import math

import omni.client
import torch
from isaacsim.robot.policy.examples.robots import Go2FlatTerrainPolicy
from isaacsim.storage.native import get_assets_root_path

from robots.go2.height_scan import HeightScanner

CHECKPOINT_ASSET_VERSION = "5.1"
CHECKPOINT_RELATIVE_PATH = (
    "/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Rough-Unitree-Go2-v0/checkpoint.pt"
)


def _load_actor(device: torch.device) -> torch.nn.Sequential:
    # The assets root ends in the running simulator's version, e.g. ".../Assets/Isaac/6.0".
    path = get_assets_root_path().rsplit("/", 1)[0] + f"/{CHECKPOINT_ASSET_VERSION}" + CHECKPOINT_RELATIVE_PATH
    result, _, content = omni.client.read_file(path)
    if result != omni.client.Result.OK:
        raise RuntimeError(f"could not read rough-terrain checkpoint {path}: {result}")
    checkpoint = torch.load(io.BytesIO(memoryview(content).tobytes()), map_location=device, weights_only=True)
    state = checkpoint.get("actor_state_dict") or checkpoint["model_state_dict"]
    weights = sorted(
        (int(k.split(".")[-2]), k) for k in state if k.endswith(".weight") and k.startswith(("actor.", "mlp."))
    )
    layers: list[torch.nn.Module] = []
    for index, key in weights:
        weight, bias = state[key], state[key.replace(".weight", ".bias")]
        linear = torch.nn.Linear(weight.shape[1], weight.shape[0], device=device)
        linear.load_state_dict({"weight": weight, "bias": bias})
        layers += [linear] if index == weights[-1][0] else [linear, torch.nn.ELU()]
    return torch.nn.Sequential(*layers).eval()


class Go2RoughTerrainPolicy(Go2FlatTerrainPolicy):
    def __init__(self, prim_path: str, position: list[float] | None = None) -> None:
        super().__init__(prim_path=prim_path, position=position)
        device = torch.device(str(self.robot._device))
        self.policy = _load_actor(device)
        self.height_scanner = HeightScanner.from_stage(str(device), exclude_prefix=prim_path)

    def _compute_observation(self, command):
        proprioception = super()._compute_observation(command)
        position, orientation = self.robot.get_world_poses()
        w, x, y, z = (float(v) for v in orientation.numpy()[0])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return torch.cat([proprioception, self.height_scanner.scan(position.numpy()[0], yaw)])

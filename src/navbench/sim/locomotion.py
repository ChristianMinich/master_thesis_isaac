"""Frozen Go2 locomotion wrapper.

Reimplements the already-proven pattern in
``isaac_unitree_starter/robots/go2/go2_controller.py`` (NVIDIA's own pretrained
``Go2FlatTerrainPolicy``, no training needed) inside ``navbench`` directly
rather than importing across package boundaries. This IS the frozen
velocity-command locomotion base BENCHMARK_SPEC asks every approach under
test to share -- every approach only ever emits ``(vx, vy, yaw_rate)`` through
``HighLevelAction``; none of them touch this file.

Requires a live USD stage and running ``SimulationApp`` -- import and call
only via ``<isaacsim>/python.sh``.
"""

from __future__ import annotations

from isaacsim.robot.policy.examples.robots import Go2FlatTerrainPolicy

from navbench.domain.action import HighLevelAction
from navbench.domain.types import Pose

DEFAULT_PRIM_PATH = "/World/Go2"
DEFAULT_SPAWN_POSITION = [0.0, 0.0, 0.5]
BASE_LINK_RELATIVE_PATH = "Geometry/base"
"""Matches ``isaac_unitree_starter/robots/go2/go2_controller.py``'s identical
constant -- both wrap the same Mujoco Menagerie Go2 USD asset, so the base
link sits at the same relative path regardless of which wrapper spawned it."""


class FrozenGo2Locomotion:
    """Owns the Go2 articulation + NVIDIA's pretrained flat-terrain policy."""

    def __init__(self, prim_path: str = DEFAULT_PRIM_PATH, position: list | None = None) -> None:
        self._prim_path = prim_path
        self._position = list(position) if position is not None else list(DEFAULT_SPAWN_POSITION)
        self.policy: Go2FlatTerrainPolicy | None = None
        self._ready = False

    def spawn(self) -> None:
        """Create the Go2 articulation and load its locomotion policy on the stage."""
        self.policy = Go2FlatTerrainPolicy(prim_path=self._prim_path, position=self._position)

    def on_physics_step(self, dt: float, action: HighLevelAction) -> None:
        """Advance the robot by one physics step given the current high-level command.

        Mirrors ``go2_controller.py``'s ``on_physics_step``: initializes on the
        first valid physics tensor step, then forwards ``(vx, vy, yaw_rate)``
        through the policy every call after that.
        """
        if self.policy is None:
            return
        if not self.policy.robot.is_physics_tensor_entity_valid():
            self._ready = False
        if self._ready:
            import torch

            device = torch.device(str(self.policy.robot._device))
            command = torch.tensor(
                [action.cmd_vx_mps, action.cmd_vy_mps, action.cmd_yaw_rate_rps], device=device
            )
            self.policy.forward(dt, command)
        else:
            self._ready = True
            self.policy.initialize()
            self.policy.post_reset()

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def base_link_path(self) -> str:
        """World-space prim path of the robot's base link -- the mount point
        for sensors (``sim/perception.py``'s ``CameraTargetDetector``)."""
        return f"{self._prim_path}/{BASE_LINK_RELATIVE_PATH}"

    def base_pose(self) -> Pose:
        """Return the robot base's current world pose as a ``navbench`` ``Pose``.

        ``Articulation.get_world_poses()`` returns orientation as ``wxyz``;
        ``navbench.domain.types.Pose`` stores ``xyzw`` (see its module
        docstring), so the quaternion is reordered here, once, at the boundary.
        """
        positions, orientations = self.policy.robot.get_world_poses()
        pos = positions.numpy()[0]
        w, x, y, z = (float(v) for v in orientations.numpy()[0])
        return Pose((float(pos[0]), float(pos[1]), float(pos[2])), (x, y, z, w))

import math

from navbench.agents.scripted_expert import ScriptedExpertAgent
from navbench.domain.types import Pose
from navbench.sim.perception import SensorPerception


def _perception(visible: bool, bearing_rad: float = 0.0, distance_m: float = 0.0) -> SensorPerception:
    return SensorPerception(
        self_pose=Pose.from_xy_yaw(0.0, 0.0, 0.0),
        target_visible=visible,
        target_bearing_rad=bearing_rad,
        target_distance_m=distance_m,
        nearest_obstacle_m=math.inf,
    )


def test_requests_termination_when_already_in_band() -> None:
    agent = ScriptedExpertAgent()
    action = agent.act(_perception(True, bearing_rad=0.0, distance_m=0.8))
    assert action.terminate_trigger == 1.0
    assert action.cmd_vx_mps == 0.0


def test_turns_toward_a_target_to_the_left() -> None:
    agent = ScriptedExpertAgent()
    action = agent.act(_perception(True, bearing_rad=math.radians(60.0), distance_m=4.0))
    assert action.terminate_trigger == 0.0
    assert action.cmd_yaw_rate_rps > 0.0


def test_walks_forward_when_already_facing_the_target() -> None:
    agent = ScriptedExpertAgent()
    action = agent.act(_perception(True, bearing_rad=0.0, distance_m=5.0))
    assert action.cmd_vx_mps > 0.0
    assert math.isclose(action.cmd_yaw_rate_rps, 0.0, abs_tol=1e-9)


def test_action_respects_velocity_limits() -> None:
    agent = ScriptedExpertAgent()
    action = agent.act(_perception(True, bearing_rad=0.0, distance_m=50.0))
    assert action.cmd_vx_mps <= agent.limits.vx_max + 1e-9


def test_searches_by_turning_when_target_not_visible() -> None:
    agent = ScriptedExpertAgent()
    action = agent.act(_perception(False))
    assert action.terminate_trigger == 0.0
    assert action.cmd_vx_mps == 0.0
    assert action.cmd_yaw_rate_rps == agent.search_yaw_rate

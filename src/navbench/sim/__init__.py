"""Isaac Sim integration: ground-truth scoring, sensor-grounded perception,
the frozen locomotion wrapper, and the live inspection-episode loop.

``scoring`` and ``perception``'s ``SensorPerception`` dataclass are
import-safe without Isaac Sim running (pure geometry on ``navbench.domain``
types; ``perception.CameraTargetDetector`` defers its Isaac imports to
``__init__``, not module import time, for the same reason). ``locomotion``
and ``inspection_env`` import ``isaacsim``/``pxr`` at module level and must be
run with ``<isaacsim>/python.sh``.
"""

from navbench.sim.perception import CameraTargetDetector, SensorPerception
from navbench.sim.scoring import InspectionScorer, ScoringConfig

__all__ = ["CameraTargetDetector", "InspectionScorer", "ScoringConfig", "SensorPerception"]

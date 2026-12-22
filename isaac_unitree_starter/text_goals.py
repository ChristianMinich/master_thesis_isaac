"""Text prompt -> goal position: "go to the nearest chair", "walk to the box", "go to 2, -1.5".

Grounding uses the simulator's own object labels (the ClassRegistry each perception-dataset
target already declares), i.e. ground truth, not vision. To ground from the camera instead,
replace `scene_objects`: everything after it only needs named boxes in world coordinates.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

STAND_OFF_M = (0.55, 0.75, 0.95)  # distance from an object's box at which to stop, preferred first
BODY_CLEARANCE_M = 0.4
SYNONYMS = {
    "chair": ("chair", "seat", "stool"),
    "table": ("table", "desk"),
    "obstacle_box": ("box", "crate", "cube", "obstacle"),
    "crate": ("crate", "box"),
    "sofa": ("sofa", "couch"),
    "lectern": ("lectern", "podium"),
    "vr_treadmill": ("treadmill", "vr platform"),
}
PROMPT_WORDING = ("go to the {}", "walk to the {}", "move to the {}", "head over to the {}", "find the {}", "{}")
UNSEEN_WORDING = ("please walk over to the {}", "can you go and stand by the {}?")  # for tests only
_NUMBER = r"(-?\d+(?:\.\d+)?)"
_POSITION = re.compile(rf"\bx?\s*=?\s*{_NUMBER}\s*(?:,|\s)\s*(?:y\s*=?\s*)?{_NUMBER}")


class PromptError(ValueError):
    """The prompt could not be turned into a goal; the message says what would work."""


@dataclass(frozen=True)
class SceneObject:
    name: str
    label: str
    low: tuple[float, float]
    high: tuple[float, float]

    @property
    def center(self) -> tuple[float, float]:
        return (self.low[0] + self.high[0]) / 2, (self.low[1] + self.high[1]) / 2


@dataclass(frozen=True)
class TextGoal:
    position: tuple[float, float]
    target: str


def scene_objects(scene_name: str) -> list[SceneObject]:
    """Labelled objects of the live stage; empty if the scene declares no labels."""
    import omni.usd
    from pxr import Usd, UsdGeom

    from perception_dataset.targets import TARGET_REGISTRY

    stage = omni.usd.get_context().get_stage()
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    objects = []
    for target in TARGET_REGISTRY.values():
        if target.scene_name != scene_name:
            continue
        for path, label in target.registry.prim_labels.items():
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                box = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
                low, high = box.GetMin(), box.GetMax()
                objects.append(SceneObject(path.rsplit("/", 1)[-1], label, (low[0], low[1]), (high[0], high[1])))
    return objects


def random_prompt(objects: list[SceneObject], rng, unseen_wording: bool = False) -> str:
    """A prompt for a random object that is the only one of its kind, so the words alone settle it."""
    labels = [o.label for o in objects]
    names = sorted(_words(label)[0] for label in set(labels) if labels.count(label) == 1)
    return rng.choice(UNSEEN_WORDING if unseen_wording else PROMPT_WORDING).format(rng.choice(names))


def _words(label: str) -> tuple[str, ...]:
    return SYNONYMS.get(label, (label.replace("_", " "),))


def _choose(prompt: str, candidates: list[SceneObject], pose, visited: Sequence[str]) -> SceneObject:
    x, y, yaw = pose

    def distance(o: SceneObject) -> float:
        return math.dist(o.center, (x, y))

    def leftness(o: SceneObject) -> float:
        dx, dy = o.center[0] - x, o.center[1] - y
        return -math.sin(yaw) * dx + math.cos(yaw) * dy

    if re.search(r"\b(other|another|next|different)\b", prompt):
        names = {o.name for o in candidates}
        last = next((name for name in reversed(visited) if name in names), None)  # last one of this kind
        candidates = [o for o in candidates if o.name != last] or candidates
    if re.search(r"\bleft\b", prompt):
        return max(candidates, key=leftness)
    if re.search(r"\bright\b", prompt):
        return min(candidates, key=leftness)
    if re.search(r"\b(farthest|furthest|far)\b", prompt):
        return max(candidates, key=distance)
    return min(candidates, key=distance)


def _stand_off(target: SceneObject, clearance_map, robot_xy) -> tuple[float, float]:
    """A free spot beside the object that the robot can walk to: close to it, and not a long way."""
    routes = clearance_map.routes_from(robot_xy)
    (x0, y0), (x1, y1) = target.low, target.high
    options = []
    for rank, margin in enumerate(STAND_OFF_M):
        for k in range(24):
            angle = 2 * math.pi * k / 24
            spot = (
                target.center[0] + math.cos(angle) * ((x1 - x0) / 2 + margin),
                target.center[1] + math.sin(angle) * ((y1 - y0) / 2 + margin),
            )
            if clearance_map.at(spot) >= BODY_CLEARANCE_M and math.isfinite(routes.cost_to(spot)):
                options.append((routes.cost_to(spot) + rank, spot))
    if not options:
        raise PromptError(f"there is no free floor next to {target.name} that can be reached")
    return min(options)[-1]


def resolve(prompt: str, objects: list[SceneObject], clearance_map, pose, visited: Sequence[str] = ()) -> TextGoal:
    """Turn `prompt` into a goal, given the robot's (x, y, yaw) and earlier targets, oldest first.

    Raises:
        PromptError: if it names nothing known, or the spot cannot be stood on. The robot
            should then stay put rather than guess.
    """
    text = prompt.lower()
    match = _POSITION.search(text)
    if match:
        spot = (float(match[1]), float(match[2]))
        if clearance_map is not None and clearance_map.at(spot) < 0.25:
            raise PromptError(f"position {spot} is outside the room or too close to an obstacle")
        return TextGoal(spot, f"position {spot}")

    named = []
    for label in {o.label for o in objects}:
        # A label's own name beats another label's synonym: "stool" is a stool if the scene has one.
        hits = [
            (m.start(), w != label, label)
            for w in _words(label) for m in re.finditer(rf"\b{re.escape(w)}(?:e?s)?\b", text)
        ]
        if hits:
            named.append(min(hits))
    if not named:
        known = ", ".join(sorted({_words(o.label)[0] for o in objects})) or "none in this scene"
        raise PromptError(f"no known object in {prompt!r}. Objects: {known}. Or give a position such as 'go to 1.5, -2'.")
    label = min(named)[-1]
    target = _choose(text, [o for o in objects if o.label == label], pose, visited)
    return TextGoal(_stand_off(target, clearance_map, pose[:2]), target.name)

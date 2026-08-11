"""ClassRegistry: the one place a dataset target declares its detection classes
and which scene prims carry which class.

Kept independent of any particular scene/robot/capture code so a new target
(e.g. an industrial pipe-inspection scene with corrosion/crack/leak classes)
is just a new ClassRegistry pointing at a new scene's prim paths -- semantics
labeling, capture, and YOLO export never need to change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassRegistry:
    """One dataset target's detection classes and prim->class semantic labels.

    Attributes:
        name: Registry key (e.g. "go2_room"), used on the CLI via --target.
        classes: Ordered class names; list index is the YOLO class id.
        prim_labels: Stage prim path -> class name, for every object this
            target wants labeled/detected. Every value must be in `classes`.
    """

    name: str
    classes: list[str]
    prim_labels: dict[str, str]

    def __post_init__(self) -> None:
        if not self.classes:
            raise ValueError(f"ClassRegistry {self.name!r}: classes must not be empty")
        if len(self.classes) != len(set(self.classes)):
            raise ValueError(f"ClassRegistry {self.name!r}: classes must not contain duplicates: {self.classes}")
        unknown = sorted(set(self.prim_labels.values()) - set(self.classes))
        if unknown:
            raise ValueError(f"ClassRegistry {self.name!r}: prim_labels reference undeclared classes: {unknown}")

    def class_id(self, class_name: str) -> int:
        """YOLO class index for a class name (raises ValueError if not declared)."""
        return self.classes.index(class_name)

"""name -> class registry for config-driven construction (§3, §9).

One Registry per kind (agents, encoders, ...) rather than a single global dict, so a
typo'd lookup in the wrong namespace fails immediately instead of returning an
unrelated class that merely happens to share a name.
"""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._entries: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def _decorator(cls: type[T]) -> type[T]:
            if name in self._entries and self._entries[name] is not cls:
                raise ValueError(f"{self._kind} registry: {name!r} already registered to {self._entries[name]!r}")
            self._entries[name] = cls
            return cls

        return _decorator

    def get(self, name: str) -> type[T]:
        try:
            return self._entries[name]
        except KeyError:
            available = ", ".join(sorted(self._entries)) or "<empty>"
            raise KeyError(f"unknown {self._kind} {name!r}; available: {available}") from None

    def build(self, name: str, /, *args, **kwargs) -> T:
        return self.get(name)(*args, **kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def names(self) -> list[str]:
        return sorted(self._entries)


AGENTS: Registry = Registry("agent")
ENCODERS: Registry = Registry("encoder")
METRIC_PROBES: Registry = Registry("metric_probe")

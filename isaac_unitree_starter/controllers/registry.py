"""Controller registry: name -> movement-policy class, so a headless-safe
command source can be picked by a plain string (e.g. generate_dataset.py's
--controller CLI arg), mirroring scenes/registry.py and
perception_dataset/targets/__init__.py's pattern.

Every registered controller shares one constructor signature --
(command_device, go2_controller, bounds_half_extent=None, seed=None) -- and
exposes .update(dt) returning a [v_x, v_y, w_z] command tensor, so callers
never branch on which one is active. KeyboardController isn't registered here:
it needs a live app window/keyboard and is driven interactively by main.py
instead, not by generate_dataset.py's headless capture loop.

CONTROLLER_NAMES is a plain tuple with no isaacsim imports, so it stays
importable from a process that never creates a SimulationApp -- e.g.
generate_dataset_batch.py, which only orchestrates generate_dataset.py
subprocesses and must not import isaacsim.core.* itself (Isaac Sim errors out
if those are imported before a SimulationApp exists in the *same* process).
The actual controller classes are only imported lazily, inside
get_controller_registry()/build_controller(), which generate_dataset.py calls
after its own SimulationApp is up.
"""

from __future__ import annotations

from typing import Any

CONTROLLER_NAMES: tuple[str, ...] = ("random_walk", "orbit", "spin_in_place")


def get_controller_registry() -> dict[str, type]:
    """name -> Controller class, importing the controller modules on first use."""
    from controllers.orbit_controller import OrbitController
    from controllers.random_walk_controller import RandomWalkController
    from controllers.spin_in_place_controller import SpinInPlaceController

    return {
        "random_walk": RandomWalkController,
        "orbit": OrbitController,
        "spin_in_place": SpinInPlaceController,
    }


def build_controller(
    name: str,
    command_device: str,
    go2_controller: Any,
    bounds_half_extent: tuple[float, float] | None = None,
    seed: int | None = None,
):
    """Instantiate the registered controller for `name` (see CONTROLLER_NAMES).

    Raises:
        ValueError: If no controller is registered under that name.
    """
    registry = get_controller_registry()
    controller_cls = registry.get(name)
    if controller_cls is None:
        available = ", ".join(sorted(registry))
        raise ValueError(f"Unknown controller {name!r}. Available controllers: {available}")
    return controller_cls(
        command_device=command_device,
        go2_controller=go2_controller,
        bounds_half_extent=bounds_half_extent,
        seed=seed,
    )

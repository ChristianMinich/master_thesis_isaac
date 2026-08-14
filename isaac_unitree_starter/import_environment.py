"""Interactively import assets/environment/kf121_final.usdc with its texture intact, so
its orientation/scale can be fixed by hand in the viewport and the corrected scene saved
(Kit's File > Save As, or adapt save_scene.py) -- an automatic correction wasn't reliable:
the scan's own bounding box doesn't indicate a usable orientation or floor level (see
deploy_door_nav_policy.py's dev notes for what was tried).

Sublayers the file rather than referencing a specific prim into a new location: the
environment has no default prim (two top-level prims, /surface and /material) and
referencing just /surface drops its material:binding to /material (a sibling, not a
descendant -- USD reference composition doesn't carry that along). Sublayering merges the
file's content at the same absolute paths it was authored at, so the relationship -- and
the texture -- resolves correctly.
"""

from __future__ import annotations

from isaacsim import SimulationApp

import argparse
import os

parser = argparse.ArgumentParser(description="Interactively import the scanned environment with its texture")
parser.add_argument(
    "--environment",
    default="../assets/environment/kf121_final.usdc",
    help="USD/USDC environment to import (path relative to this file's directory, or absolute)",
)
parser.add_argument("--headless", action="store_true")
args, _unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdLux  # noqa: E402


def main() -> None:
    stage = omni.usd.get_context().get_stage()

    # No light source of its own -- without this the viewport is just black.
    UsdLux.DomeLight.Define(stage, "/World/skyLight").CreateIntensityAttr(1000.0)

    env_path = args.environment
    if not os.path.isabs(env_path):
        env_path = os.path.normpath(os.path.join(os.path.dirname(__file__), env_path))
    print(f">>> [import] sublayering environment (with material): {env_path}", flush=True)
    stage.GetRootLayer().subLayerPaths.append(env_path)

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()
    print(
        ">>> [import] loaded. Select /surface in the Stage panel, fix its orientation/scale "
        "with the Move/Rotate/Scale gizmo or the Property panel, then File > Save As.",
        flush=True,
    )

    while simulation_app.is_running():
        simulation_app.update()

    print(">>> [import] shutting down.", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        raise

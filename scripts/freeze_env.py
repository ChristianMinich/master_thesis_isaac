"""Generate `ENVIRONMENT.lock.md` at the repo root (PLAN.md Phase 6.1, SPEC.md §2).

SPEC.md §2 says half the irreproducibility in this literature is unpinned base
configs, and demands every run's metadata record the pinned Isaac Lab commit. This
script is the one place that determines "what's actually installed right now" so that
claim is checkable instead of asserted.

Reuses the git-commit + defensive-module-probe pattern from
`src/navbench/runtime/provenance.py` (a different package in this same repo that
already solved "what Isaac Sim/Isaac Lab version is this" once) rather than
reinventing it. Isaac Sim's version additionally falls back to reading the `VERSION`
file at the Isaac Sim install root, because `isaacsim.core.version` lives inside a Kit
extension that is only importable once a full Kit app has booted (confirmed by
actually trying the bare import: it raises `ModuleNotFoundError` under plain
`python.sh -c "import isaacsim.core.version"`, no AppLauncher running) -- booting a
whole Kit app just to read a version string would make this script minutes slower for
no benefit, so the VERSION file (already present in every Isaac Sim install) is
checked first for this specific field.

Must be run through Isaac Sim's bundled Python (see this repo's PLAN.md /
CLAUDE-facing instructions -- `isaaclab`/`rsl_rl`/`torch` are not pip-installed
anywhere else):

    PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh scripts/freeze_env.py

No AppLauncher / live sim needed -- every field here comes from package metadata,
`__version__` attributes, or `git`/`nvidia-smi` subprocesses, none of which require a
running Kit instance.
"""

from __future__ import annotations

import datetime
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAAC_LAB_ROOT = Path("/home/deepspace/Dokumente/dettler/IsaacLab")
ISAAC_SIM_ROOT = Path("/home/deepspace/Dokumente/dettler/isaacsim")
FASTTD3_ROOT = REPO_ROOT / "third_party" / "FastTD3"

UNKNOWN = "unknown"


def _run(args: list[str], cwd: Path | None = None, timeout: float = 10.0) -> str | None:
    try:
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_commit(repo_root: Path) -> tuple[str, bool]:
    """Return (commit_hash, is_dirty). Commit is `"unknown"` if git/the repo is
    unavailable -- mirrors `navbench.runtime.provenance.git_commit`, but returns the
    dirty flag separately instead of baking it into the string, since the lockfile
    table wants it as its own column."""
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_root)
    if not commit:
        return UNKNOWN, False
    status = _run(["git", "status", "--porcelain"], cwd=repo_root)
    return commit, bool(status)


def rsl_rl_version() -> str:
    import importlib.metadata as metadata

    try:
        return metadata.version("rsl-rl-lib")
    except metadata.PackageNotFoundError:
        return UNKNOWN


def isaac_lab_version() -> str:
    for module_name in ("isaaclab", "omni.isaac.lab"):
        try:
            module = __import__(module_name)
        except Exception:
            continue
        version = getattr(module, "__version__", None)
        if version:
            return str(version)
    return UNKNOWN


def isaac_sim_version() -> str:
    # Module probe first (works if something upstream already booted a Kit app in this
    # process), VERSION file second (works cold, which is the common case for this
    # script), "unknown" last.
    for module_name in ("isaacsim.core.version", "omni.isaac.version"):
        try:  # pragma: no cover - requires a running Kit app
            module = __import__(module_name, fromlist=["get_version"])
            version = module.get_version()
        except Exception:
            continue
        if isinstance(version, (tuple, list)) and version:
            return str(version[0])
        if version:
            return str(version)
    version_file = ISAAC_SIM_ROOT / "VERSION"
    if version_file.is_file():
        text = version_file.read_text().strip()
        if text:
            return text
    return UNKNOWN


def torch_versions() -> tuple[str, str]:
    try:
        import torch
    except Exception:
        return UNKNOWN, UNKNOWN
    return str(torch.__version__), str(torch.version.cuda or UNKNOWN)


def gpu_model() -> str:
    out = _run(["nvidia-smi", "-L"])
    if not out:
        return UNKNOWN
    # "GPU 0: NVIDIA GeForce RTX 5090 (UUID: GPU-...)" -> "NVIDIA GeForce RTX 5090"
    first_line = out.splitlines()[0]
    if ":" in first_line and "(" in first_line:
        return first_line.split(":", 1)[1].split("(", 1)[0].strip()
    return first_line.strip()


def _fmt_commit(commit: str, dirty: bool) -> str:
    if commit == UNKNOWN:
        return UNKNOWN
    short = commit[:12]
    return f"`{short}` (dirty)" if dirty else f"`{short}`"


def build_lockfile() -> str:
    repo_commit, repo_dirty = git_commit(REPO_ROOT)
    lab_commit, lab_dirty = git_commit(ISAAC_LAB_ROOT)
    fasttd3_commit, fasttd3_dirty = git_commit(FASTTD3_ROOT)
    rsl_rl_v = rsl_rl_version()
    isaac_sim_v = isaac_sim_version()
    isaac_lab_v = isaac_lab_version()
    torch_v, torch_cuda_v = torch_versions()
    python_v = platform.python_version()
    gpu = gpu_model()
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    lines = [
        "# ENVIRONMENT.lock.md",
        "",
        f"Generated by `scripts/freeze_env.py` at {now}. Do not hand-edit -- re-run the",
        "script when any component below changes. See SPEC.md §2 for why this file exists:",
        '"half the irreproducibility in this literature is unpinned base configs."',
        "",
        "| Component | Version | Note |",
        "|---|---|---|",
        f"| Isaac Sim | {isaac_sim_v} | read from `{ISAAC_SIM_ROOT}/VERSION` (module probe requires a running Kit app) |",
        f"| Isaac Lab | {isaac_lab_v} (commit {_fmt_commit(lab_commit, lab_dirty)}) | checkout at `{ISAAC_LAB_ROOT}`; reward/obs defaults drift between commits -- this is the one that matters |",
        f"| rsl-rl-lib | {rsl_rl_v} | via `importlib.metadata.version(\"rsl-rl-lib\")` |",
        f"| FastTD3 (vendored) | commit {_fmt_commit(fasttd3_commit, fasttd3_dirty)} | `third_party/FastTD3`, MIT-licensed vendor copy (PLAN.md Phase 2.1) |",
        f"| PyTorch | {torch_v} | CUDA {torch_cuda_v} |",
        f"| Python | {python_v} | via `{ISAAC_SIM_ROOT}/python.sh` -- NOT system `python3`, which cannot import isaaclab/rsl_rl at all |",
        f"| GPU | {gpu} | `nvidia-smi -L` |",
        f"| go2-paradigms (this repo) | commit {_fmt_commit(repo_commit, repo_dirty)} | working tree at generation time |",
        "",
        "## Notes",
        "",
        "- The pinned Isaac Lab commit above MUST be written into every run's",
        "  `metadata.json` (SPEC.md §9) -- this file is the source of truth for that",
        "  value, not a config default.",
        "- Isaac Sim's version is read from its install-root `VERSION` file rather than",
        "  probing `isaacsim.core.version.get_version()` live, because that module lives",
        "  inside a Kit extension that only imports successfully once a full Kit app has",
        "  booted (confirmed empirically, not assumed) -- see this script's module",
        "  docstring.",
        "- A `(dirty)` marker on any commit means the working tree had uncommitted",
        "  changes at generation time; treat runs generated against a dirty Isaac Lab or",
        "  FastTD3 checkout as provisionally reproducible only.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    content = build_lockfile()
    out_path = REPO_ROOT / "ENVIRONMENT.lock.md"
    out_path.write_text(content)
    print(f"[freeze_env] wrote {out_path}")
    print(content)


if __name__ == "__main__":
    main()

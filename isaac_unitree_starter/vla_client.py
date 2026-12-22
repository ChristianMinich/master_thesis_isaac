"""Talks to scripts/smolvla_server.py, which runs SmolVLA in its own Python environment.

SmolVLA needs packages that would clash with Isaac Sim's, so it lives in a separate
environment (VLA_PYTHON) and the two processes exchange images and commands on localhost.
"""

from __future__ import annotations

import os
import subprocess
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

VLA_PYTHON = os.environ.get("VLA_PYTHON", "F:/isaac6/vla-env/Scripts/python.exe")
SERVER = Path(__file__).resolve().parents[1] / "scripts" / "smolvla_server.py"
STARTUP_S = 180.0


class VlaClient:
    def __init__(self, checkpoint: Path) -> None:
        if not (checkpoint / "vla.json").exists():
            raise FileNotFoundError(f"no fine-tuned VLA at {checkpoint} -- run scripts/train_smolvla.py")
        key = os.urandom(16)
        environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        with Listener(("127.0.0.1", 0), authkey=key) as listener:
            command = [VLA_PYTHON, str(SERVER), "--checkpoint", str(checkpoint), "--port", str(listener.address[1])]
            self._process = subprocess.Popen(command, env=environment | {"VLA_KEY": key.hex()})
            listener._listener._socket.settimeout(STARTUP_S)  # else a crashed server would hang us
            self._connection = listener.accept()
        self.name = self._connection.recv()

    def reset(self, prompt: str) -> None:
        self._connection.send(("reset", prompt))
        self._connection.recv()

    def act(self, rgb: np.ndarray, state: np.ndarray) -> list[float]:
        """[vx, vy, wz] for a camera image (H x W x 3, uint8) and the robot's gravity direction."""
        rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        self._connection.send(("act", rgb.shape, rgb.tobytes(), [float(v) for v in state]))
        return self._connection.recv()

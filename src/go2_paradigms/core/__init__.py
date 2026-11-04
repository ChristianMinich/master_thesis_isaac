"""Framework-agnostic contracts shared by every arm, env, and eval component.

Nothing under `core/` imports isaaclab, torch is the only hard dependency (already
required by every consumer). This is what lets eval/ (§8 of SPEC.md) import Agent as a
structural type without ever importing an agent implementation.
"""

from __future__ import annotations

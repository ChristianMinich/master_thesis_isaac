"""One adapter per arm, all structurally implementing core.interfaces.Agent (§4).

`AGENTS` (core.registry) is populated by each module's `@AGENTS.register("...")`
decorator when imported -- nothing is auto-imported here, since importing
dreamer_agent.py etc. shouldn't require their (currently unvendored) third-party
dependencies just to build a PPO run.
"""

from __future__ import annotations

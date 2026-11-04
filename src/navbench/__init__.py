"""navbench: simulation-based benchmark for comparing robot-navigation approaches.

Current packages (see PLAN_BENCHMARK.md for what's built vs. planned):

- ``navbench.domain``   -- framework-free types, semantics, task/success criteria,
  action interface, sensor calibration. No Isaac imports.
- ``navbench.runtime``  -- clock, seeding, provenance, logging. No Isaac imports.
- ``navbench.episodes`` -- goal sampling, episode records, time/energy budgets.
- ``navbench.eval``     -- frozen metric schema + evaluation harness.
- ``navbench.scenes``   -- scene-family builders (Isaac Sim USD authoring).
- ``navbench.sim``      -- Isaac Sim integration: locomotion wrapper, scoring, the
  live inspection-episode loop.
- ``navbench.agents``   -- baseline/approach agents.

``navbench.core``/``navbench.plugins`` described in PROJECT.md were never built --
do not import them.
"""

__version__ = "0.1.0"
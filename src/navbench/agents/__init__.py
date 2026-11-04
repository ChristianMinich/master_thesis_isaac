"""Baseline/approach agents. One baseline for this slice: a ground-truth-assisted
scripted expert (``go2_unified_inspection_dataset_and_model_pipelines.md`` §16's
"Ground-truth expert" baseline), used to validate the harness end to end. The
real multi-approach comparison (modular/RL/VLA/world-model/hybrid, BENCHMARK_SPEC
IV1) is future work -- see PLAN_BENCHMARK.md.
"""

from navbench.agents.scripted_expert import ScriptedExpertAgent

__all__ = ["ScriptedExpertAgent"]

"""Reusable nn.Modules, arm-agnostic (SPEC.md §6). Each implements core.interfaces.Encoder
or is a standalone building block (RSSM) composed into an agent, never agent-specific
logic itself.
"""

from __future__ import annotations

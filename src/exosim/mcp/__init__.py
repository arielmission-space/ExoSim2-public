"""MCP integration helpers for ExoSim.

Exports are loaded lazily (PEP 562) so importing lightweight submodules such
as :mod:`exosim.mcp.jobs` does not pull in ``exosim.recipes`` and the full
scientific stack at import time.
"""

from __future__ import annotations

__all__ = [
    "customisation_guide",
    "exosim_project_context",
    "inspect_output",
    "knowledge_base_manifest_tool",
    "list_pipelines",
    "run_pipeline",
    "search_knowledge_base",
    "validate_config",
]


def __getattr__(name: str):
    if name in __all__:
        from exosim.mcp import tools

        value = getattr(tools, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

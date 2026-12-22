"""Tests for lazy imports in exosim.mcp and exosim.exosim."""

import subprocess
import sys


def test_mcp_jobs_does_not_import_recipes() -> None:
    code = (
        "import sys, exosim.mcp.jobs; "
        "assert 'exosim.recipes' not in sys.modules, 'exosim.recipes was imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cli_module_does_not_import_recipes() -> None:
    code = (
        "import sys, exosim.exosim; "
        "assert 'exosim.recipes' not in sys.modules, 'exosim.recipes was imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_mcp_lazy_exports_resolve() -> None:
    import exosim.mcp as mcp
    from exosim.mcp import pipelines

    for name in mcp.__all__:
        assert callable(getattr(mcp, name))
    assert "focalplane" in pipelines.PIPELINES

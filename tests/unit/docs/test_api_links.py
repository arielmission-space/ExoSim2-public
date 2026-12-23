"""Tests for the Sphinx extension that finds the pages of the API names."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

EXTENSION = Path(__file__).resolve().parents[3] / "docs/source/_ext/api_links.py"

pytestmark = pytest.mark.skipif(
    not EXTENSION.is_file(), reason="the documentation is not in this copy of ExoSim"
)


@pytest.fixture(scope="module")
def api_links():
    """The extension, which is not part of the exosim package."""
    spec = importlib.util.spec_from_file_location("api_links", EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("np.ndarray", "numpy.ndarray"),
        ("u.Quantity", "astropy.units.Quantity"),
        ("QTable", "astropy.table.QTable"),
        ("matplotlib.pyplot.Axes", "matplotlib.axes.Axes"),
        # imported in the package, defined in one of its modules
        ("exosim.log.Logger", "exosim.log.logger.Logger"),
        ("exosim.output.HDF5Output", "exosim.output.hdf5.hdf5.HDF5Output"),
        # inherited: documented in the class that defines it
        (
            "exosim.plots.ndrs_plotter.NDRsPlotter.plot",
            "exosim.plots.frames_plotter.FramesPlotter.plot",
        ),
        # already right, a type alias, unknown
        ("exosim.models.signal.Signal", "exosim.models.signal.Signal"),
        ("ArrayType", "exosim.utils.types.ArrayType"),
        ("exosim.log.missing", "exosim.log.missing"),
        ("numpy.ndarray", "numpy.ndarray"),
    ],
)
def test_canonical_name(api_links, name, expected):
    assert api_links.canonical_name(name) == expected


def fake_sphinx(calls):
    """Return an application and an environment that record the lookups."""

    def resolve_xref(env, refdoc, builder, role, target, node, contnode):
        calls.append((refdoc, role, target))
        return "link"

    domain = SimpleNamespace(resolve_xref=resolve_xref)
    return SimpleNamespace(builder=None), SimpleNamespace(domains={"py": domain})


def test_find_link_to_an_exosim_page(api_links):
    calls = []
    app, env = fake_sphinx(calls)
    node = {
        "refdomain": "py",
        "reftype": "class",
        "reftarget": "exosim.log.Logger",
        "refdoc": "page",
    }
    assert api_links.find_link(app, env, node, None) == "link"
    assert calls == [("page", "obj", "exosim.log.logger.Logger")]


def test_find_link_leaves_other_packages_to_intersphinx(api_links):
    calls = []
    app, env = fake_sphinx(calls)
    node = {"refdomain": "py", "reftype": "class", "reftarget": "np.ndarray"}
    assert api_links.find_link(app, env, node, None) is None
    assert node["reftarget"] == "numpy.ndarray"
    assert calls == []


def test_find_link_ignores_other_domains(api_links):
    node = {"refdomain": "std", "reftype": "ref", "reftarget": "u.label"}
    assert api_links.find_link(*fake_sphinx([]), node, None) is None
    assert node["reftarget"] == "u.label"

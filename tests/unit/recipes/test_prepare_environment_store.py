"""``CreateFocalPlane.prepare_environment(out, store=False)`` computes the
sources, foregrounds and telescope path without writing them.

ArielRad3 deletes the ``sky`` and ``telescope`` groups of every target when it
prunes its output, so it can skip writing them. The returned signals must be
the same as when they are written.
"""

from types import SimpleNamespace

import astropy.units as u
import h5py
import numpy as np
import pytest

from exosim.output import SetOutput
from exosim.recipes.create_focal_plane import CreateFocalPlane


@pytest.fixture
def recipe(prepare_inputs_fixture):
    config = prepare_inputs_fixture()
    return SimpleNamespace(
        mainConfig=config,
        payloadConfig=config["payload"],
        wl_grid=np.linspace(0.5, 7.8, 200) * u.um,
        time_grid=np.array([0.0]) * u.hr,
    )


def _prepare(recipe, path, store):
    with SetOutput(str(path)).use(append=True) as out:
        sources, path_ = CreateFocalPlane.prepare_environment(recipe, out, store=store)
    with h5py.File(path, "r") as f:
        groups = sorted(k for k in f if k != "info")
    return sources, path_, groups


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], dict):
            _same(a[k], b[k])
        else:
            np.testing.assert_array_equal(a[k].data, b[k].data)
            assert a[k].data_units == b[k].data_units


def test_store_false_writes_nothing_and_returns_the_same(recipe, tmp_path):
    src_w, path_w, groups_w = _prepare(recipe, tmp_path / "w.h5", store=True)
    src_n, path_n, groups_n = _prepare(recipe, tmp_path / "n.h5", store=False)
    assert groups_w == ["sky", "telescope"]
    assert groups_n == []
    assert len(src_w) > 0
    assert len(path_w) > 0
    _same(src_w, src_n)
    _same(path_w, path_n)

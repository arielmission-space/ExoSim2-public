"""The PRF cache key must tell apart the analytic PSF windows it builds.

Two configurations that build different tables must not share a key, or the
second channel built in a process takes the first one's table.
"""

from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

from exosim.tasks.instrument.populate_focal_plane import PopulateFocalPlane
from exosim.tasks.instrument.populate_focal_plane_prf import PopulateFocalPlanePrf


def _focal_plane(osf, n=16):
    return SimpleNamespace(
        metadata={"oversampling": osf},
        data=np.zeros((1, n * osf, n * osf)),
        spectral=np.linspace(1.0, 2.0, n * osf),
        spectral_units=u.um,
    )


def _parameters(psf):
    return {
        "type": "photometer",
        "Fnum_x": 10 * u.dimensionless_unscaled,
        "Fnum_y": 10 * u.dimensionless_unscaled,
        "detector": {"delta_pix": 18 * u.um, "spatial_pix": 16, "spectral_pix": 16},
        "psf": psf,
        "value": "X",
    }


def _window(parameters, osf):
    _nodes, cube = PopulateFocalPlanePrf.load_fine_psf(
        parameters, _focal_plane(osf), 10
    )
    return cube.shape[1:]


def test_explicit_window_key_depends_on_the_oversampling():
    p = _parameters({"shape": "Airy", "size_x": 9, "size_y": 9})
    # the window is given in focal-plane sub-pixels, so it changes with osf
    assert _window(p, 1) != _window(p, 3)
    assert PopulateFocalPlanePrf.cache_key(
        p, _focal_plane(1)
    ) != PopulateFocalPlanePrf.cache_key(p, _focal_plane(3))


def test_default_window_and_nzero_4_have_different_keys():
    default = _parameters({"shape": "Airy"})
    rings = _parameters({"shape": "Airy", "nzero": 4})
    # the default window is the detector, nzero=4 a window set by the rings
    assert _window(default, 1) != _window(rings, 1)
    fp = _focal_plane(1)
    assert PopulateFocalPlanePrf.cache_key(
        default, fp
    ) != PopulateFocalPlanePrf.cache_key(rings, fp)


@pytest.mark.parametrize("given", ["size_x", "size_y"])
def test_half_a_window_is_refused(given):
    p = _parameters({"shape": "Airy", given: 9})
    with pytest.raises(ValueError, match="size_x and size_y"):
        _window(p, 1)
    with pytest.raises(ValueError, match="size_x and size_y"):
        PopulateFocalPlane.load_psf(p, _focal_plane(1), None)

"""Each distinct light curve is computed once.

A light curve depends only on the planet radius and the limb darkening
coefficients of its wavelength (the other transit parameters are shared), so
wavelengths with the same values get the same curve. Computing it once and
copying it gives the model computed wavelength by wavelength, bit for bit.
"""

import astropy.units as u
import numpy as np
import pytest

import exosim.tasks.astrosignal.estimate_planetary_signal as eps
from exosim.tasks.astrosignal.estimate_planetary_signal import (
    EstimatePlanetarySignal,
    distinct_light_curves,
)


def test_constant_radius_and_coefficients_give_one_curve():
    first, inverse = distinct_light_curves(np.full(5, 0.1), np.array([0.3, 0.2]))
    assert first.tolist() == [0]
    assert inverse.tolist() == [0, 0, 0, 0, 0]


def test_varying_radius_gives_one_curve_per_value():
    rp = np.array([0.1, 0.2, 0.1, 0.3, 0.2])
    first, inverse = distinct_light_curves(rp, np.array([0.3]))
    # every wavelength maps to a representative with its own radius
    np.testing.assert_array_equal(rp[first][inverse], rp)
    assert len(first) == 3


def test_coefficients_per_wavelength_are_part_of_the_key():
    rp = np.full(4, 0.1)
    ldc = np.array([[0.3, 0.3, 0.4, 0.3], [0.1, 0.2, 0.1, 0.1]])  # (n_coeff, n_wl)
    first, inverse = distinct_light_curves(rp, ldc)
    assert len(first) == 3
    np.testing.assert_array_equal(ldc[:, first][:, inverse], ldc)


def _run(rp, n_wl, monkeypatch, calls):
    real = eps.transit_light_curve

    def counting(*args):
        calls.append(args[0])
        return real(*args)

    monkeypatch.setattr(eps, "transit_light_curve", counting)
    params = {
        "planet": {
            "t0": 0 * u.s,
            "period": 1 * u.s,
            "sma": 15,
            "inc": 87 * u.deg,
            "ecc": 0,
            "w": 90 * u.deg,
            "limb_darkening": "quadratic",
            "limb_darkening_coefficients": "[0.3, 0.1]",
            "rp": rp,
        }
    }
    return EstimatePlanetarySignal()(
        timeline=np.arange(-0.05, 0.05, 0.0005) * u.s,
        wl_grid=np.linspace(1, 2, n_wl) * u.um,
        ch_parameters={},
        source_parameters=params,
    )


@pytest.fixture(autouse=True)
def _one_job(monkeypatch):
    # the counting wrapper must run in this process
    from exosim.utils import RunConfig

    monkeypatch.setattr(RunConfig, "n_job", 1)


def test_flat_spectrum_is_computed_once_and_equals_batman(monkeypatch):
    """One batman call for 20 equal wavelengths, each row equal to batman's
    own light curve bit for bit."""
    import batman

    calls = []
    timeline, model = _run(0.12, 20, monkeypatch, calls)
    assert len(calls) == 1
    assert model.shape[0] == 20

    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.0, 1.0, 0.12, 15.0, 87.0, 0.0, 90.0
    p.limb_dark, p.u = "quadratic", [0.3, 0.1]
    t = timeline.to_value(u.s)
    expected = batman.TransitModel(p, t).light_curve(p)
    for row in model:
        np.testing.assert_array_equal(row, expected)

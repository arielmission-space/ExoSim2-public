"""Bin edges of rebin and the time bins temporal_rebin fills beyond the data."""

import astropy.units as u
import numpy as np
import pytest

from exosim.models.signal import Signal
from exosim.utils.binning import bin_edges, rebin


def test_bin_edges_end_bins_as_wide_as_neighbours():
    edges = bin_edges(np.array([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(edges, [0.5, 1.5, 2.5, 3.5, 4.5])


def test_rebin_end_bins_centred_on_their_points():
    xp = np.linspace(0.0, 10.0, 10001)
    fp = 3.0 + 2.0 * xp
    x = np.arange(1.0, 9.1, 1.0)
    out = rebin(x, xp, fp)
    # a linear function averaged over a bin centred on x is its value at x
    np.testing.assert_allclose(out, 3.0 + 2.0 * x, atol=1e-3)


def _signal():
    t = np.linspace(1.0, 5.0, 4001)
    data = (10.0 + t)[:, None, None] * np.ones((t.size, 1, 3))
    return Signal(spectral=np.linspace(1.0, 2.0, 3) * u.um, data=data, time=t * u.hr)


@pytest.mark.parametrize(
    "grid",
    [np.arange(0.0, 10.1, 1.0), np.arange(0.0, 8.0, 0.5), np.linspace(0, 10, 5)],
)
def test_temporal_rebin_extrapolates_beyond_the_data(grid):
    s = _signal()
    s.temporal_rebin(grid * u.hr)
    np.testing.assert_allclose(s.data[:, 0, 0], 10.0 + grid, atol=2e-3)
    assert np.all(s.data[:, 0, :] == s.data[:, 0, :1])


def test_temporal_rebin_numeric_fill_value_outside_only():
    grid = np.arange(0.0, 10.1, 1.0)
    s = _signal()
    s.temporal_rebin(grid * u.hr, fill_value=0.0)
    inside = (grid >= 1.0) & (grid <= 5.0)
    np.testing.assert_allclose(s.data[inside, 0, 0], 10.0 + grid[inside], atol=2e-3)
    assert np.all(s.data[~inside] == 0.0)


def test_temporal_rebin_inside_the_data_unchanged_by_the_fill():
    grid = np.arange(1.5, 4.6, 1.0)
    s = _signal()
    s.temporal_rebin(grid * u.hr)
    np.testing.assert_allclose(s.data[:, 0, 0], 10.0 + grid, atol=2e-3)

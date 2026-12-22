"""Configuration errors of EstimateApertures.

They are ``ValueError`` (a wrong value in the configuration) and, for the code
written when they were ``OSError``, still ``OSError``. A missing or unknown
mode is reported as such, instead of failing later on an undefined variable.
"""

from unittest.mock import patch

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from exosim.tasks.radiometric.estimate_apertures import (
    ApertureConfigurationError,
    EstimateApertures,
)


def _inputs():
    table = QTable()
    table["wavelength"] = [1.0, 1.1, 1.2] * u.um
    table["left_bin_edge"] = [0.95, 1.05, 1.15] * u.um
    table["right_bin_edge"] = [1.05, 1.15, 1.25] * u.um
    return table, np.ones((32, 64))


def _model(description, wl_grid=None):
    table, focal_plane = _inputs()
    task = EstimateApertures()
    with patch.object(task, "debug"), patch.object(task, "error"):
        return task.model(table, focal_plane, description, wl_grid)


@pytest.mark.parametrize(
    ("description", "message"),
    [
        ({"spectral_mode": "wl_solution", "spatial_mode": "column"}, "wavelength grid"),
        ({"spectral_mode": "unsupported", "spatial_mode": "column"}, "spectral mode"),
        ({"spectral_mode": "row", "spatial_mode": "unsupported"}, "spatial mode"),
        ({"auto_mode": "bin", "EnE": 0.9}, "wavelength grid"),
        ({"auto_mode": "unsupported"}, "auto_mode"),
        ({}, "no aperture mode"),
    ],
)
def test_configuration_errors(description, message):
    with pytest.raises(ApertureConfigurationError, match=message) as caught:
        _model(description)
    assert isinstance(caught.value, ValueError)
    # code written for the old exception still catches it
    assert isinstance(caught.value, OSError)


def test_valid_modes_still_work():
    out = _model({"auto_mode": "full"})
    assert out["aperture_shape"][0] == "rectangular"
    assert out["aperture_size"][0] == 32 * 64

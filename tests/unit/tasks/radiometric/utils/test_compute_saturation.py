"""compute_saturation: the timing tasks can be chosen from the configuration."""

from collections import OrderedDict
from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable

from exosim.tasks.radiometric.utils.compute_saturation import compute_saturation


class _FakeSaturation:
    """Stands in for SaturationChannel: 10 s to saturation in every bin."""

    def __call__(self, table, description, input_file, channels_path):
        n = int(np.sum(table["ch_name"] == description["value"]))
        # lists, as SaturationChannel returns
        return [10.0 * u.s] * n, [1.0 * u.ct / u.s] * n, [0.5 * u.ct / u.s] * n


def _table():
    table = QTable()
    table["ch_name"] = ["phot", "spec", "spec"]
    table["wavelength"] = [1.0, 2.0, 3.0] * u.um
    return table


def _payload(radiometric_spec):
    return {
        "channel": OrderedDict(
            [
                ("phot", {"value": "phot", "radiometric": {}}),
                ("spec", {"value": "spec", "radiometric": radiometric_spec}),
            ]
        )
    }


@pytest.fixture
def fake_saturation():
    with patch(
        "exosim.tasks.radiometric.SaturationChannel", return_value=_FakeSaturation()
    ):
        yield


def test_tasks_named_in_the_configuration_are_used(fake_saturation):
    # documented in timing_model.rst: both tasks can be replaced by name
    radiometric = {
        "integration_time_task": "ComputeIntegrationTime",
        "observation_efficiency_task": "ComputeObservationEfficiencyFromDeadTime",
        "dead_time": 10.0 * u.s,
    }
    table, _ = compute_saturation(_table(), _payload(radiometric), input="unused")

    spec = table[table["ch_name"] == "spec"]
    # efficiency = t_int / (t_int + t_dead) = 10 / (10 + 10)
    np.testing.assert_allclose(spec["observation_efficiency"], 0.5)
    np.testing.assert_allclose(spec["frame_time"].to_value(u.s), 20.0)
    # the other channel keeps the default efficiency of 1
    phot = table[table["ch_name"] == "phot"]
    np.testing.assert_allclose(phot["observation_efficiency"], 1.0)
    np.testing.assert_allclose(table["integration_time"].to_value(u.s), 10.0)


def test_default_tasks_without_configuration(fake_saturation):
    table, _ = compute_saturation(_table(), _payload({}), input="unused")
    np.testing.assert_allclose(table["observation_efficiency"], 1.0)
    np.testing.assert_allclose(table["frame_time"].to_value(u.s), 10.0)

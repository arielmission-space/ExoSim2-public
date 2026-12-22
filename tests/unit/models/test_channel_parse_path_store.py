"""``Channel.parse_path(store=False)`` computes the path without writing it."""

import astropy.units as u
import h5py
import numpy as np
import pytest

import exosim.utils as utils
from exosim.models.channel import Channel
from exosim.output import SetOutput
from exosim.tasks.load.load_options import LoadOptions


@pytest.fixture
def photometer(payload_file):
    config = LoadOptions()(filename=payload_file)
    wl = utils.grids.wl_grid(
        config["wl_grid"]["wl_min"],
        config["wl_grid"]["wl_max"],
        config["wl_grid"]["logbin_resolution"],
    )
    tt = utils.grids.time_grid(
        config["time_grid"]["start_time"],
        config["time_grid"]["end_time"],
        config["time_grid"]["low_frequencies_resolution"],
    )
    return config["payload"]["channel"]["Photometer"], wl, tt


def _parse(tmp_path, photometer, name, **kwargs):
    description, wl, tt = photometer
    output = SetOutput(str(tmp_path / f"{name}.h5"))
    with output.use() as out:
        channel = Channel(parameters=description, wavelength=wl, time=tt, output=out)
        path = channel.parse_path(light_path=None, **kwargs)
    with h5py.File(tmp_path / f"{name}.h5") as f:
        groups = set(f[description["value"]].keys())
    return path, groups


def test_parse_path_store_false_does_not_write_the_path(tmp_path, photometer):
    stored, stored_groups = _parse(tmp_path, photometer, "stored")
    kept, kept_groups = _parse(tmp_path, photometer, "kept", store=False)

    # the default writes the path group and the efficiency
    assert {"path", "efficiency"} <= stored_groups
    # without storing, the path group is missing but the efficiency, which
    # later steps read back from the file, is still written
    assert "path" not in kept_groups
    assert "efficiency" in kept_groups

    # the returned path is the same
    assert stored.keys() == kept.keys()
    for key in stored:
        a, b = stored[key], kept[key]
        assert a.data_units == b.data_units
        np.testing.assert_array_equal(a.data, b.data)
        np.testing.assert_array_equal(a.spectral, b.spectral)
    assert u.Quantity(stored["efficiency"].data).size > 0

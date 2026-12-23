"""The number of datasets about the jitter does not grow with the observation."""

import astropy.units as u
import h5py
import numpy as np
import pytest

from exosim.models.signal import CountsPerSecond
from exosim.output import SetOutput
from exosim.recipes import CreateNDRs
from exosim.tasks.subexposures import PrepareInstantaneousReadOut


def _prepare(path, n_exposures):
    """Prepare the readout of a small channel with jitter, and store it."""
    osf, npix = 3, 8
    focal_plane = CountsPerSecond(
        data=np.ones((1, npix * osf, npix * osf)) * u.ct / u.s,
        spectral=np.arange(npix * osf),
        metadata={"oversampling": osf},
    )
    main_parameters = {
        "time_grid": {
            "start_time": 0.0 * u.hr,
            "end_time": 1.0 * u.hr,
            "low_frequencies_resolution": 1.0 * u.hr,
        }
    }
    parameters = {
        "value": "channel",
        "type": "photometer",
        "detector": {
            "plate_scale": 1.0 * u.arcsec / u.pixel,
            "delta_pix": 18 * u.um,
            "oversampling": osf,
        },
        "readout": {
            "readout_frequency": 1.0 * u.Hz,
            "n_NRDs_per_group": 2,
            "n_groups": 2,
            "n_sim_clocks_Ground": 1,
            "n_sim_clocks_first_NDR": 1,
            "n_sim_clocks_Reset": 1,
            # NDRs of different lengths, as in a real ramp
            "n_sim_clocks_groups": 3,
            "n_exposures": n_exposures,
        },
    }
    time = np.arange(40) * u.s
    jitter = np.sin(time.value) * u.arcsec.to(u.deg) * u.deg
    with SetOutput(str(path)).use(append=False, cache=True) as out:
        readout, _ = PrepareInstantaneousReadOut()(
            main_parameters=main_parameters,
            parameters=parameters,
            focal_plane=focal_plane,
            pointing_jitter=(jitter, jitter, time),
            output_file=out.create_group("channels").create_group("channel"),
        )
    return readout


def _count_datasets(path):
    names = []
    with h5py.File(path, "r") as f:
        f.visititems(
            lambda name, item: (
                names.append(name) if isinstance(item, h5py.Dataset) else None
            )
        )
    return len(names)


def test_datasets_do_not_grow_with_the_exposures(tmp_path):
    short, long = tmp_path / "short.h5", tmp_path / "long.h5"
    _prepare(short, 1)
    _prepare(long, 5)
    assert _count_datasets(short) == _count_datasets(long)


def test_jitter_steps_of_each_ndr_are_in_the_file(tmp_path):
    path = tmp_path / "se.h5"
    readout = _prepare(path, 3)
    with h5py.File(path, "r") as f:
        group = f["channels/channel/instantaneous_readout_params"]
        start = group["ndr_start_cumulative_sequence"][()].astype(int)
        stop = group["ndr_end_cumulative_sequence"][()].astype(int)
        jitter = group["x_jit/value"][()]
        averaged = group["x_jit_averaged/value"][()]
    assert start.size == stop.size == 12  # 3 exposures of 4 NDRs
    expected = [jitter[a:b].mean() for a, b in zip(start, stop, strict=True)]
    np.testing.assert_allclose(averaged, expected)
    np.testing.assert_allclose(averaged, readout["x_jit_averaged"].value)


@pytest.mark.parametrize("old_file", [False, True])
def test_ndrs_do_not_copy_the_indexes_of_older_files(tmp_path, old_file):
    path = tmp_path / "se.h5"
    _prepare(path, 1)
    n_ndr, n_pix = 2, 4
    with h5py.File(path, "a") as f:
        f.require_group("info")
        channel = f["channels/channel"]
        channel.create_group("simulation_data")
        channel.create_dataset("SubExposures/data", data=np.ones((n_ndr, n_pix, n_pix)))
        channel.create_group("SubExposures/metadata")
        if old_file:  # 2.5.0 and before: one dataset for each sub-exposure
            channel["instantaneous_readout_params"].create_dataset(
                "jit_indexes/se/0", data=np.arange(3)
            )

    recipe = CreateNDRs.__new__(CreateNDRs)
    recipe.input = str(path)
    recipe.set_log_name()
    with SetOutput(str(tmp_path / "ndr.h5")).use(append=False, cache=True) as out:
        sub_ndrs, _ = recipe.prepare_output(
            np.arange(n_pix) * u.um,
            np.arange(n_pix) * u.um,
            np.arange(n_ndr) * u.hr,
            np.ones(n_ndr) * u.s,
            "channel",
            out.create_group("channel"),
        )
        sub_ndrs._temp_output[0].close()
    with h5py.File(tmp_path / "ndr.h5", "r") as f:
        kept = set(f["channel/simulation_data"])
    assert {"x_jit", "y_jit", "x_jit_averaged", "y_jit_averaged"} <= kept
    assert "jit_indexes" not in kept

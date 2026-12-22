"""A payload with one channel gives the same radiometric table as with more."""

import os

import h5py
import numpy as np
import pytest
from astropy.io.misc.hdf5 import read_table_hdf5

import exosim.recipes as recipes
from exosim.tasks.load import LoadOptions


def _main_config(project_root):
    examples = os.path.abspath(os.path.join(project_root, "examples"))
    return LoadOptions()(
        filename=os.path.join(examples, "radiometric", "main_radiometric.xml"),
        config_path=examples,
    )


def _photometer_rows(output_file, target):
    with h5py.File(output_file, "r") as f:
        table = read_table_hdf5(f["radiometric"][target], path="table")
    return table[table["ch_name"] == "Photometer"]


@pytest.mark.slow
def test_single_channel_matches_the_same_channel_in_a_payload(project_root, tmp_path):
    both = _main_config(project_root)
    single = _main_config(project_root)
    # with one channel LoadOptions gives the description itself, not a mapping
    single["payload"]["channel"] = single["payload"]["channel"]["Photometer"]

    recipes.RadiometricModel(options_file=both, output_file=str(tmp_path / "both.h5"))
    recipes.RadiometricModel(
        options_file=single, output_file=str(tmp_path / "single.h5")
    )

    with h5py.File(tmp_path / "both.h5", "r") as f:
        targets = list(f["radiometric"].keys())
    assert targets
    for target in targets:
        ref = _photometer_rows(tmp_path / "both.h5", target)
        out = _photometer_rows(tmp_path / "single.h5", target)
        assert len(out) == len(ref) > 0
        # the payload with both channels can have columns that only the
        # spectrometer fills: the photometer's own columns must all be there
        assert set(out.colnames) <= set(ref.colnames)
        for col in out.colnames:
            if col == "ch_name":
                continue
            np.testing.assert_array_equal(
                np.asarray(getattr(out[col], "value", out[col])),
                np.asarray(getattr(ref[col], "value", ref[col])),
                err_msg=f"{target}: {col}",
            )

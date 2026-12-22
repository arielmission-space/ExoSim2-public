"""copy_file copies a whole HDF5 tree into another file."""

import h5py
import numpy as np

from exosim.output.hdf5.utils import copy_file


def test_copies_tree_values_attributes_and_chunks(tmp_path):
    cube = np.arange(24.0).reshape(4, 2, 3)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.attrs["creator"] = "test"
        group = f.create_group("channels/Photometer")
        group.attrs["units"] = "ct"
        dataset = group.create_dataset("data", data=cube, chunks=(2, 2, 3))
        dataset.attrs["datatype"] = "counts"
        f["name"] = "text"

    with (
        h5py.File(tmp_path / "a.h5") as f,
        h5py.File(tmp_path / "b.h5", "w") as g,
    ):
        copy_file(f, g)

    with h5py.File(tmp_path / "b.h5") as g:
        assert g.attrs["creator"] == "test"
        assert g["channels/Photometer"].attrs["units"] == "ct"
        copied = g["channels/Photometer/data"]
        np.testing.assert_array_equal(copied[()], cube)
        assert copied.attrs["datatype"] == "counts"
        assert copied.chunks == (2, 2, 3)
        assert g["name"][()] == b"text"
        assert sorted(g) == ["channels", "name"]


def test_copy_leaves_out_the_space_of_deleted_data(tmp_path):
    """The NDR recipe copies its output to get rid of the deleted groups."""
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["kept"] = np.arange(3)
        f["deleted"] = np.zeros(100_000)
    with h5py.File(tmp_path / "a.h5", "a") as f:
        del f["deleted"]
        with h5py.File(tmp_path / "b.h5", "w") as g:
            copy_file(f, g)
    assert (tmp_path / "b.h5").stat().st_size < 100_000

"""File compaction after pruning keeps every dataset as it was."""

import h5py
import numpy as np

from exosim.utils.output_cleaners import _compact_hdf5_file


def test_compaction_keeps_data_layout_and_attributes(tmp_path):
    path = tmp_path / "f.h5"
    data = np.arange(1000.0).reshape(10, 100)
    with h5py.File(path, "w") as f:
        f.attrs["root"] = "r"
        g = f.create_group("a/b")
        g.attrs["unit"] = "ct"
        d = g.create_dataset("x", data=data, chunks=(5, 50), compression="gzip")
        d.attrs["axis"] = 1
        # a dataset with no data (null dataspace), as h5py writes h5py.Empty
        f.create_dataset("empty", data=h5py.Empty("f8"))
        f.create_dataset("gone", data=np.ones(10_000))
        del f["gone"]
    _compact_hdf5_file(str(path))
    with h5py.File(path, "r") as f:
        assert f.attrs["root"] == "r"
        assert f["a/b"].attrs["unit"] == "ct"
        x = f["a/b/x"]
        np.testing.assert_array_equal(x[()], data)
        assert x.chunks == (5, 50)
        assert x.compression == "gzip"
        assert x.attrs["axis"] == 1
        assert f["empty"].shape is None
        assert "gone" not in f

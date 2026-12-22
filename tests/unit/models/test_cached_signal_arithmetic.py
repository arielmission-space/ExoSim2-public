"""Arithmetic on a Signal stored in an HDF5 file (``cached=True``).

The result of an operation lives in memory: it does not write a dataset in the
output file, and its data are the result of the operation. A cached copy is
still made by ``copy()``, which keeps its documented behaviour.
"""

import astropy.units as u
import h5py
import numpy as np
import pytest

from exosim.models.signal import Counts, Signal
from exosim.output import SetOutput


def _datasets(path):
    names = []
    with h5py.File(path, "r") as f:
        f.visititems(
            lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None
        )
    return sorted(names)


@pytest.fixture
def cached(tmp_path):
    path = tmp_path / "out.h5"
    with SetOutput(str(path)).use(append=True) as out:
        sig = Counts(
            spectral=np.arange(4) * u.um,
            data=np.arange(24.0).reshape(2, 3, 4),
            time=np.arange(2) * u.hr,
            spatial=np.arange(3) * u.um,
            cached=True,
            output=out,
            dataset_name="sig",
        )
        yield sig, path, out


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (lambda s: s + 1 * u.ct, lambda d: d + 1),
        (lambda s: s - 1 * u.ct, lambda d: d - 1),
        (lambda s: s * 2, lambda d: d * 2),
        (lambda s: 2 * s, lambda d: d * 2),
        (lambda s: s / 2, lambda d: d / 2),
        (lambda s: s // 2, lambda d: d // 2),
    ],
)
def test_result_is_in_memory_and_holds_the_result(cached, operation, expected):
    sig, path, out = cached
    before = _datasets(path)
    result = operation(sig)
    out.flush()
    assert not result.cached
    assert result.dataset is None
    np.testing.assert_array_equal(
        result.data, expected(np.arange(24.0).reshape(2, 3, 4))
    )
    # the operand is untouched and no dataset was added to the file
    np.testing.assert_array_equal(sig.dataset[()], np.arange(24.0).reshape(2, 3, 4))
    assert _datasets(path) == before


def test_signal_operand_also_works(cached):
    sig, path, out = cached
    before = _datasets(path)
    result = sig + sig
    out.flush()
    assert not result.cached
    np.testing.assert_array_equal(result.data, 2 * np.arange(24.0).reshape(2, 3, 4))
    assert _datasets(path) == before


def test_copy_still_caches_by_default(cached):
    sig, path, out = cached
    copy = sig.copy(dataset_name="sig_copy")
    out.flush()
    assert copy.cached
    np.testing.assert_array_equal(copy.dataset[()], sig.dataset[()])
    assert "sig_copy/data" in _datasets(path)


def test_copy_cached_false_gives_an_in_memory_signal(cached):
    sig, path, out = cached
    before = _datasets(path)
    copy = sig.copy(cached=False)
    out.flush()
    assert not copy.cached
    assert copy.dataset is None
    np.testing.assert_array_equal(copy.data, sig.data)
    assert _datasets(path) == before


def test_in_memory_arithmetic_is_unchanged():
    sig = Signal(spectral=np.arange(3) * u.um, data=np.ones((1, 1, 3)))
    result = sig * 3
    assert not result.cached
    np.testing.assert_array_equal(result.data, 3 * np.ones((1, 1, 3)))

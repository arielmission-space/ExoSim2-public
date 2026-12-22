"""The process-level cache and the digest of the inputs of a computation."""

import os

import astropy.units as u
import numpy as np
import pytest
from astropy.table import MaskedColumn, QTable, Table

from exosim.utils.process_cache import (
    ProcessCache,
    cache_option,
    content_digest,
    file_signature,
)


def test_cache_evicts_the_least_recently_used():
    cache = ProcessCache(size=len)
    built = []

    def get(key, **limits):
        return cache.get(key, lambda: built.append(key) or "xx", **limits)

    for key in "ab":
        get(key, max_entries=2, max_bytes=100)
    get("a", max_entries=2, max_bytes=100)
    get("c", max_entries=2, max_bytes=100)  # evicts b
    get("a", max_entries=2, max_bytes=100)
    assert built == ["a", "b", "c"]
    assert cache.info() == {"entries": 2, "bytes": 4, "hits": 2, "misses": 3}
    # the newest entry stays even if it alone is over the limit
    get("d", max_entries=2, max_bytes=1)
    assert cache.info()["entries"] == 1
    cache.clear()
    assert cache.info() == {"entries": 0, "bytes": 0, "hits": 0, "misses": 0}


def test_a_failed_build_is_not_kept():
    cache = ProcessCache(size=len)

    def fail():
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        cache.get("a", fail, max_entries=2, max_bytes=10)
    assert cache.get("a", lambda: "ok", max_entries=2, max_bytes=10) == "ok"


def _inputs():
    return {
        "value": "M1",
        "temperature": 60.0 * u.K,
        "n": 3,
        "data": Table({"wl": np.linspace(1, 2, 5000) * u.um, "r": np.ones(5000)}),
    }


def test_equal_content_gives_the_same_digest():
    assert content_digest(_inputs()) == content_digest(_inputs())


def _change_value(d):
    # one row in the middle of a long table, by less than 12 digits: neither
    # the printed table nor rounded numbers would show it
    d["data"]["r"][2500] = np.nextafter(1.0, 2.0)


def _change_unit(d):
    d["temperature"] = 60.0 * u.deg_C


def _change_column_unit(d):
    d["data"]["wl"].unit = u.nm


def _change_type(d):
    d["n"] = "3"


def _change_key(d):
    d["m"] = d.pop("n")


def _change_mask(d):
    d["data"]["r"] = MaskedColumn(d["data"]["r"], mask=np.arange(5000) == 3)


@pytest.mark.parametrize(
    "change",
    [
        _change_value,
        _change_unit,
        _change_column_unit,
        _change_type,
        _change_key,
        _change_mask,
    ],
)
def test_any_change_of_content_changes_the_digest(change):
    other = _inputs()
    change(other)
    assert content_digest(other) != content_digest(_inputs())


def test_nesting_and_boundaries_are_part_of_the_digest():
    assert content_digest(["ab", "c"]) != content_digest(["a", "bc"])
    assert content_digest([[1], 2]) != content_digest([[1, 2]])
    assert content_digest(QTable({"a": [1.0] * u.m})) != content_digest(
        QTable({"a": [1.0] * u.s})
    )


def test_content_that_cannot_be_described_has_no_digest():
    """The text of an unknown object may hold a memory address, which another
    object can take later: such inputs must not be used as a key."""
    assert content_digest({"a": object()}) is None
    assert content_digest(np.array([object()])) is None
    assert content_digest([lambda: 0]) is None


def test_file_signature_follows_the_file(tmp_path):
    path = tmp_path / "a.dat"
    assert file_signature(path) == (str(path),)
    path.write_text("one")
    first = file_signature(path)
    path.write_text("two")
    os.utime(path, ns=(1, 1))
    assert file_signature(path) != first


def test_cache_option():
    assert cache_option(" off ", "x") is False
    assert cache_option("True", "x") is True
    assert cache_option(False, "x") is False
    with pytest.raises(ValueError, match="<cache>"):
        cache_option("maybe", "<cache>")

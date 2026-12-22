"""The optical elements are loaded once per process for equal inputs."""

import os

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.table import Table

from exosim.tasks.load import load_optical_element as module
from exosim.tasks.load.load_optical_element import LoadOpticalElement
from exosim.tasks.load.load_optical_element_hdf5 import LoadOpticalElementHDF5
from exosim.tasks.load.load_options import LoadOptions
from exosim.tasks.parse import ParsePath

WL = np.linspace(1.0, 3.0, 20) * u.um
TT = np.linspace(0.0, 2.0, 3) * u.hr


@pytest.fixture(autouse=True)
def empty_cache():
    module.clear_optical_element_cache()
    yield
    module.clear_optical_element_cache()


def _table_element(reflectivity=0.9, **extra):
    wl = np.linspace(0.5, 4.0, 50)
    return {
        "value": "M1",
        "temperature": 80 * u.K,
        "wavelength_key": "wl",
        "efficiency_key": "r",
        "emissivity_key": "e",
        "data": Table(
            {"wl": wl * u.um, "r": np.full(50, reflectivity), "e": np.full(50, 0.03)}
        ),
        **extra,
    }


def _write(path, reflectivity):
    with h5py.File(path, "w") as f:
        g = f.create_group("m1")
        g["wl"] = np.linspace(0.5, 4.0, 50)
        g["r"] = np.full(50, reflectivity)
        g["e"] = np.full(50, 0.03)


def _hdf5_element(path, **extra):
    return {
        "value": "M1",
        "temperature": 80 * u.K,
        "hdf5_file": str(path),
        "group_key": "m1",
        "wavelength_key": "wl",
        "efficiency_key": "r",
        "emissivity_key": "e",
        **extra,
    }


def _load(cls, parameters, wl=WL, tt=TT):
    return cls()(parameters=parameters, wavelength=wl, time=tt)


def _counts():
    info = module.optical_element_cache_info()
    return info["misses"], info["hits"]


def _assert_same(a, b):
    for x, y in zip(a, b, strict=True):
        assert type(x) is type(y)
        assert x.data_units == y.data_units
        for name in ("data", "spectral", "time", "spatial"):
            np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
        assert x.metadata == y.metadata


def test_equal_elements_are_loaded_once():
    first = _load(LoadOpticalElement, _table_element())
    second = _load(LoadOpticalElement, _table_element())
    assert _counts() == (1, 1)
    _assert_same(first, second)
    # and equal to the element loaded without the cache
    _assert_same(second, _load(LoadOpticalElement, _table_element(cache="False")))
    assert _counts() == (1, 1)


def test_changing_an_element_does_not_change_the_next_one():
    """ParsePath multiplies the radiance in place and writes its metadata."""
    reference = _load(LoadOpticalElement, _table_element(cache=False))
    for _ in range(3):
        radiance, efficiency = _load(LoadOpticalElement, _table_element())
        _assert_same((radiance, efficiency), reference)
        radiance *= 2.0
        radiance.metadata["solid_angle"] = 1 * u.sr
        radiance.data[:] = 0.0
        efficiency.data[:] = 0.0
        efficiency.spectral[:] = 0.0


def test_different_inputs_are_different_elements():
    _load(LoadOpticalElement, _table_element())
    other = _load(LoadOpticalElement, _table_element(reflectivity=0.5))
    np.testing.assert_allclose(other[1].data, 0.5)
    _load(LoadOpticalElement, _table_element(), wl=WL * 1.1)
    _load(LoadOpticalElement, _table_element(), tt=TT * 2)
    _load(LoadOpticalElement, {**_table_element(), "temperature": 90 * u.K})
    assert _counts() == (5, 0)


def test_a_changed_hdf5_file_is_read_again(tmp_path):
    path = tmp_path / "optics.h5"
    _write(path, 0.9)
    _load(LoadOpticalElementHDF5, _hdf5_element(path))
    _load(LoadOpticalElementHDF5, _hdf5_element(path))
    assert _counts() == (1, 1)

    _write(path, 0.5)  # same size, another time
    os.utime(path, ns=(10**18, 10**18))
    _, efficiency = _load(LoadOpticalElementHDF5, _hdf5_element(path))
    np.testing.assert_allclose(efficiency.data, 0.5)


def test_the_file_of_a_single_curve_is_followed_too(tmp_path):
    main, own = tmp_path / "main.h5", tmp_path / "own.h5"
    _write(main, 0.9)
    _write(own, 0.8)
    parameters = _hdf5_element(main, efficiency_hdf5_file=str(own))
    _load(LoadOpticalElementHDF5, parameters)
    _write(own, 0.4)
    os.utime(own, ns=(10**18, 10**18))
    _, efficiency = _load(LoadOpticalElementHDF5, parameters)
    np.testing.assert_allclose(efficiency.data, 0.4)


def test_a_user_loader_is_called_every_time_unless_it_opts_in():
    calls = []

    class Mine(LoadOpticalElement):
        def model(self, parameters, wavelength, time):
            calls.append("mine")
            return super().model(parameters, wavelength, time)

    class Repeatable(Mine):
        cacheable = True

    for cls in (Mine, Mine, Repeatable, Repeatable):
        _load(cls, _table_element())
    assert len(calls) == 3


def test_an_element_with_unknown_content_is_not_cached():
    for _ in range(2):
        _load(LoadOpticalElement, _table_element(extra=object()))
    assert _counts() == (0, 0)


def test_wrong_cache_option():
    with pytest.raises(ValueError, match="cache"):
        _load(LoadOpticalElement, _table_element(cache="maybe"))


def test_the_elements_of_a_payload_file_are_cached(payload_file):
    """A type that the key cannot describe would switch the cache off without
    any error: the elements read from a real XML file must hit it."""
    config = LoadOptions()(filename=payload_file)
    path = config["payload"]["channel"]["Photometer"]["optical_path"]
    paths = [ParsePath()(parameters=path, wavelength=WL, time=TT) for _ in range(2)]
    misses, hits = _counts()
    assert misses > 0
    assert hits >= misses
    _assert_same(paths[0].values(), paths[1].values())

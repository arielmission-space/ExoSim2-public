"""The figures of each product, written by exosim.plots.products."""

from pathlib import Path
from typing import ClassVar

import pytest

from exosim.plots import products


class _FakePlotter:
    """Records what is asked of it and writes an empty file for each figure."""

    calls: ClassVar[list] = []
    fail_apertures = False

    def __init__(self, input, **kwargs):
        type(self).calls.append(("init", input, kwargs))

    def __getattr__(self, name):
        def record(*args, **kwargs):
            type(self).calls.append((name, args, kwargs))
            if name == "plot_apertures" and type(self).fail_apertures:
                raise KeyError("focal_plane")
            if name == "save_fig":
                Path(args[0]).write_bytes(b"")
            if name == "plot":
                Path(args[0]).mkdir(parents=True, exist_ok=True)

        return record


@pytest.fixture
def fake(monkeypatch):
    _FakePlotter.calls = []
    _FakePlotter.fail_apertures = False
    for name in (
        "FocalPlanePlotter",
        "RadiometricPlotter",
        "SubExposuresPlotter",
        "NDRsPlotter",
    ):
        monkeypatch.setattr(products, name, _FakePlotter)
    return _FakePlotter


def test_focal_plane_figures(fake, tmp_path):
    names = products.plot_focal_plane(
        "fp.h5", str(tmp_path), time_step=3, scale="dB", focal_plane_name="fp_3.png"
    )
    assert [Path(n).name for n in names] == ["fp_3.png", "efficiency.png"]
    assert all(Path(n).exists() for n in names)
    assert ("plot_focal_plane", (), {"time_step": 3, "scale": "dB"}) in fake.calls


def test_radiometric_figures(fake, tmp_path):
    names = products.plot_radiometric("r.h5", str(tmp_path), table_path="t")
    assert [Path(n).name for n in names] == ["radiometric.png", "apertures.png"]
    assert fake.calls[0] == ("init", "r.h5", {"table_path": "t"})


def test_radiometric_without_apertures(fake, tmp_path):
    names = products.plot_radiometric("r.h5", str(tmp_path), apertures=False)
    assert [Path(n).name for n in names] == ["radiometric.png"]
    assert not any(c[0] == "plot_apertures" for c in fake.calls)


def test_aperture_error_is_raised_without_a_handler(fake, tmp_path):
    fake.fail_apertures = True
    with pytest.raises(KeyError):
        products.plot_radiometric("r.h5", str(tmp_path))


def test_aperture_error_goes_to_the_handler(fake, tmp_path):
    fake.fail_apertures = True
    errors = []
    names = products.plot_radiometric(
        "r.h5", str(tmp_path), aperture_error=errors.append
    )
    assert [Path(n).name for n in names] == ["radiometric.png"]
    assert [type(e) for e in errors] == [KeyError]
    assert not (tmp_path / "apertures.png").exists()


@pytest.mark.parametrize("kind", ["subexposures", "ndrs"])
def test_cube_products_go_to_the_plotter(fake, tmp_path, kind):
    products.plot_product(kind, "c.h5", str(tmp_path / "out"))
    assert ("plot", (str(tmp_path / "out"),), {}) in fake.calls


def test_unknown_product(tmp_path):
    with pytest.raises(ValueError, match="unknown product"):
        products.plot_product("spectra", "x.h5", str(tmp_path))

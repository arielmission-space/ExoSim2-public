"""The focal-plane and radiometric plotters on small real files, with the
channels at the root (one target) or under ``targets/<name>`` (target list)."""

import astropy.units as u
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.table import QTable

from exosim.models.signal import Counts, Dimensionless, Signal
from exosim.output import SetOutput
from exosim.plots import FocalPlanePlotter, RadiometricPlotter

BANDS = {"A": (1.0, 2.0), "B": (2.0, 4.0)}


def _write_channels(path, prefix, extra=None):
    with SetOutput(str(path)).use(append=True) as out:
        group = out
        for name in prefix:
            group = group.create_group(name)
        channels = group.create_group("channels")
        for name, (lo, hi) in BANDS.items():
            ch = channels.create_group(name)
            wl = np.linspace(lo, hi, 8) * u.um
            Counts(
                spectral=wl,
                data=np.ones((1, 4, 8)),
                metadata={"wl_min": lo * u.um, "wl_max": hi * u.um, "oversampling": 1},
            ).write(ch, "focal_plane")
            Dimensionless(spectral=wl, data=np.full((1, 1, 8), 0.5)).write(
                ch, "efficiency"
            )
            Signal(
                spectral=wl,
                data=np.full((1, 1, 8), 2.0),
                data_units=u.ct / u.W / u.s,
            ).write(ch, "responsivity")
            for product, value in (extra or {}).items():
                Counts(spectral=wl, data=np.full((1, 4, 8), value)).write(ch, product)
    return str(path)


@pytest.fixture(params=[(), ("targets", "T1")], ids=["single", "target_list"])
def channels_file(request, tmp_path):
    return _write_channels(tmp_path / "fp.h5", request.param)


def _bands(ax):
    return [p for p in ax.patches if isinstance(p, mpatches.Rectangle)]


def test_focal_plane_bands_are_drawn(channels_file):
    plotter = FocalPlanePlotter(input=channels_file)
    _fig, ax = plt.subplots()
    plotter.plot_bands(ax)
    # one span per channel
    assert len(_bands(ax)) == len(BANDS)
    plt.close("all")


def _table():
    table = QTable()
    table["ch_name"] = ["A", "A", "B", "B"]
    table["wavelength"] = [1.2, 1.8, 2.5, 3.5] * u.um
    table["left_bin_edge"] = [1.0, 1.5, 2.0, 3.0] * u.um
    table["right_bin_edge"] = [1.5, 2.0, 3.0, 4.0] * u.um
    table["source_signal_in_aperture"] = [100.0, 100.0, 100.0, 100.0] * u.ct / u.s
    table["total_noise"] = [1e-3, 1e-3, 2e-3, 2e-3] * u.hr**0.5
    table["a_noise"] = [1.0, 1.0, 1.0, 1.0] * u.ct / u.s
    table["b_noise"] = [5e-4, 5e-4, 5e-4, 5e-4] * u.hr**0.5
    table["c_noise"] = [7.0, 7.0, 7.0, 7.0] * u.ct  # not a noise unit
    return table


def test_noise_with_an_invalid_unit_is_left_out():
    plotter = RadiometricPlotter(input=_table())
    _fig, ax = plt.subplots()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plotter, "error", lambda *a, **k: None)
        plotter.plot_noise(ax, contribs=True)
    labels = [line.get_label() for line in ax.get_lines()]
    assert "c_noise" not in labels
    assert {"total_noise", "a_noise", "b_noise"} <= set(labels)
    plt.close("all")


def test_radiometric_efficiency_reads_the_channels_of_the_file(channels_file):
    plotter = RadiometricPlotter(input=_table())
    plotter.input = channels_file  # the table, and the file it came from
    _fig, (ax1, _ax2) = plotter.plot_efficiency()
    assert [line.get_label() for line in ax1.get_lines()] == ["A", "B"]
    plt.close("all")


def test_radiometric_efficiency_needs_a_file():
    plotter = RadiometricPlotter(input=_table())
    with pytest.raises(TypeError, match="output file"):
        plotter.plot_efficiency()
    plt.close("all")


def test_a_file_without_channels_is_reported(tmp_path):
    import h5py

    from exosim.plots.utils import find_channels_position

    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as f:
        f.create_group("info")
    with pytest.raises(ValueError, match="no channels or targets"):
        find_channels_position(str(path))


def test_noise_without_photon_columns_when_contributions_are_grouped():
    # contribs=False draws the source and foreground photon noise: a table
    # without them still gives the other terms
    plotter = RadiometricPlotter(input=_table())
    _fig, ax = plt.subplots()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plotter, "error", lambda *a, **k: None)
        plotter.plot_noise(ax, contribs=False)
    labels = [line.get_label() for line in ax.get_lines()]
    assert {"total_noise", "a_noise", "b_noise"} <= set(labels)
    plt.close("all")


def test_noise_that_is_zero_everywhere_is_left_out():
    # a zero curve cannot be drawn on the log scale of the noise plot: it is
    # left out of the axes and of the legend
    table = _table()
    table["zero_noise"] = [0.0, 0.0, 0.0, 0.0] * u.hr**0.5
    plotter = RadiometricPlotter(input=table)
    _fig, ax = plt.subplots()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plotter, "error", lambda *a, **k: None)
        plotter.plot_noise(ax, contribs=True)
    assert "zero_noise" not in [line.get_label() for line in ax.get_lines()]
    plt.close("all")


def test_aperture_image_includes_the_background_stars(tmp_path):
    import h5py

    path = _write_channels(
        tmp_path / "fp.h5", (), {"frg_focal_plane": 2.0, "bkg_focal_plane": 3.0}
    )
    with h5py.File(path, "r") as f:
        image, osf = RadiometricPlotter._focal_plane_image(f["channels/A"])
    assert osf == 1
    np.testing.assert_allclose(image, 1.0 + 2.0 + 3.0)

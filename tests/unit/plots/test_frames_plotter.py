"""The base of the sub-exposure and NDR plotters."""

from unittest.mock import patch

import astropy.units as u
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from exosim.plots.frames_plotter import FramesPlotter, format_time


@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (2 * u.hr, "2.000 h"),
        (0.02 * u.hr, "0.020 h"),
        # below 0.01 h the time is in seconds
        (0.005 * u.hr, "18.000 s"),
        (0.5 * u.s, "0.500 s"),
        # below 0.01 s, scientific notation
        (0.001 * u.s, "1.00e-03 s"),
    ],
)
def test_format_time(t, expected):
    assert format_time(t) == expected


def test_save_frame_writes_the_file_and_closes_the_figure(tmp_path):
    with (
        patch.object(FramesPlotter, "graphics"),
        patch.object(FramesPlotter, "announce"),
    ):
        plotter = FramesPlotter("unused.h5")
    open_before = len(plt.get_fignums())
    fname = tmp_path / "frame.png"
    plotter.save_frame(np.arange(12.0).reshape(3, 4), "a title", str(fname))
    assert fname.read_bytes().startswith(b"\x89PNG")
    assert len(plt.get_fignums()) == open_before


def test_plot_channel_must_be_defined(tmp_path):
    with (
        patch.object(FramesPlotter, "graphics"),
        patch.object(FramesPlotter, "announce"),
    ):
        plotter = FramesPlotter("unused.h5")
    with pytest.raises(NotImplementedError):
        plotter.plot_channel("ch", None, str(tmp_path))

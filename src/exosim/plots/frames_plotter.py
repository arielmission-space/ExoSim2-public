"""
Shared code of the plotters that draw one figure per frame of a cube.

:class:`~exosim.plots.sub_exposures_plotter.SubExposuresPlotter` and
:class:`~exosim.plots.ndrs_plotter.NDRsPlotter` differ only in the dataset they
read, the title and the file name of each figure; the rest is here.
"""

import os

import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np

import exosim.log as log
from exosim.utils.ascii_arts import observatory


def format_time(t: u.Quantity) -> str:
    """
    A time for a figure title: in seconds below 0.01 h, with three decimals, or
    in scientific notation below 0.01 s.

    Parameters
    ----------
    t: :class:`~astropy.units.Quantity`
        a time

    Returns
    -------
    str

    Examples
    --------
    >>> format_time(2 * u.hr)
    '2.000 h'
    >>> format_time(18 * u.s)
    '18.000 s'
    >>> format_time(0.001 * u.s)
    '1.00e-03 s'
    """
    if t < 0.01 * u.hr:
        t = t.to(u.s)
    if t < 0.01 * u.s:
        return f"{t.value:.2e} {t.unit}"
    return f"{t.value:.3f} {t.unit}"


class FramesPlotter(log.Logger):
    """
    Base of the plotters that save one PNG figure per frame of each channel.

    A subclass defines :meth:`plot_channel`, which reads its dataset and calls
    :meth:`save_frame` for each frame to draw.
    """

    def __init__(self, input: str) -> None:
        """
        Parameters
        ----------
        input: str
            ExoSim output file
        """
        self.set_log_name()
        self.graphics(observatory)
        self.input = input
        self.announce("started")

    def plot(self, out_dir: str) -> None:
        """
        Draw the frames of every channel, in alphabetical order of the channels.

        Parameters
        ----------
        out_dir : str
            output directory, created if missing
        """
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)

        with h5py.File(self.input, "r") as f:
            for ch in sorted(f["channels"].keys()):
                self.info(f"plotting {ch}")
                self.plot_channel(ch, f, out_dir)

    def plot_channel(self, ch: str, f: h5py.File, out_dir: str) -> None:
        """Draw the frames of one channel; defined by each subclass."""
        raise NotImplementedError

    def save_frame(self, frame: np.ndarray, title: str, fname: str) -> None:
        """
        Save one frame as an image with a colour bar, at 300 dpi.

        Parameters
        ----------
        frame : :class:`~numpy.ndarray`
            2D frame (spatial, spectral)
        title : str
            figure title
        fname : str
            output file
        """
        size_x = frame.shape[1]
        size_y = frame.shape[0]

        size_y_fig = 10
        size_x_fig = (size_y_fig * size_y / size_x) * 1.2

        fig, ax0 = plt.subplots(
            constrained_layout=True, dpi=300, figsize=(size_y_fig, size_x_fig)
        )
        ax0.set_title(title)
        im = ax0.imshow(frame, interpolation="none")
        plt.colorbar(im, ax=ax0)
        fig.savefig(fname, format="png", dpi=300)
        # one figure per frame: without closing them they all stay in memory
        plt.close(fig)
        self.info(f"plot saved in {fname}")

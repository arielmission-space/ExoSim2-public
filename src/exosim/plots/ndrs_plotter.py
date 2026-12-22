import os

import astropy.units as u
import h5py
import numpy as np

from .frames_plotter import FramesPlotter, format_time


class NDRsPlotter(FramesPlotter):
    """
    NDRs plotter.
    This class handles the methods to plot the NDRs produced by `ExoSim`.


    Examples
    ----------
    The following example, given the `test_ndr.h5` produced by Exosim,
    plots the NDRs and stores the figures in the indicated folder.

    >>> from exosim.plots import NDRsPlotter
    >>> ndrsPlotter = NDRsPlotter(input="./test_ndr.h5")
    >>> ndrsPlotter.plot("plots/")

    """

    def plot_channel(self, ch: str, f: h5py.File, out_dir: str) -> None:
        """It plots the NDRs of the first ramp of a channel."""
        ndrs, time_line, n_groups_per_ramp = self.load_ndrs(ch, f)
        for i in range(n_groups_per_ramp):
            self.plot_ndrs(ndrs, time_line, i, ch, out_dir)

    def plot_ndrs(
        self,
        ndrs: np.ndarray,
        time_line: u.Quantity,
        i: int,
        ch: str,
        out_dir: str,
    ) -> None:
        """It plots the ndrs for a given channel.

        Parameters
        ----------
        ndrs : np.ndarray
            ndrs array
        time_line : u.Quantity
            temporal array
        i : int
            index of ndr to plot
        ch : str
            channel name
        out_dir : str
            output directory name
        """
        title = f"{ch} - num {i} - time {format_time(time_line[i])}"
        self.save_frame(ndrs[i], title, os.path.join(out_dir, f"{ch}_ndrs_{i}.png"))

    def load_ndrs(self, ch: str, f: h5py.File) -> tuple[np.ndarray, u.Quantity, int]:
        """
        It loads the channel NDRs from the input file:

        Parameters
        ----------
        ch: str
            channel name
        file: :class:`h5py.File`
           input file

        Returns
        -------
        :class:`numpy.ndarray`
            NDR
        :class:`astropy.units.Quantity`
            time line
        int
            number of groups per ramp
        """
        file_path = os.path.join("channels/", ch)
        se = f[os.path.join(file_path, "NDRs")]
        ndrs = se["data"]

        time_line = se["time"][()] * u.Unit(se["time_units"][()].decode("utf-8"))

        n_groups_per_ramp = se["metadata"]["n_groups_per_ramp"][()]

        self.debug(f"NDRs loaded from {ch}")

        return ndrs, time_line, n_groups_per_ramp

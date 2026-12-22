import os

import astropy.units as u
import h5py
import numpy as np

from .frames_plotter import FramesPlotter, format_time


class SubExposuresPlotter(FramesPlotter):
    """
    Sub-Exposures plotter.
    This class handles the methods to plot all the sub-exposures produced by `ExoSim`.


    Examples
    ----------
    The following example, given the `test_file.h5` preoduced by Exosim,
    plots the sub-exposures stores the figures in the indicated folder.

    >>> from exosim.plots import SubExposuresPlotter
    >>> subExposuresPlotter = SubExposuresPlotter(
    ...     input="./test_se.h5"
    ... )
    >>> subExposuresPlotter.plot("plots/")

    """

    def plot_channel(self, ch: str, f: h5py.File, out_dir: str) -> None:
        """It plots the sub-exposures of the first ramp of a channel."""
        (
            exposures,
            time_line,
            integration_times,
            n_exposure_per_ramp,
        ) = self.load_ndrs(ch, f)

        for i in range(n_exposure_per_ramp):
            self.plot_sub_exposure(
                exposures, time_line, integration_times, i, ch, out_dir
            )

    def plot_sub_exposure(
        self,
        exposures: np.ndarray,
        time_line: u.Quantity,
        integration_times: u.Quantity,
        i: int,
        ch: str,
        out_dir: str,
    ) -> None:
        """It plots the sub-exposures for a given channel.

        Parameters
        ----------
        exposures : np.ndarray
            sub-exposures array
        time_line : u.Quantity
            temporal array
        integration_times: u.Quantity
            array for the integration times
        i : int
            index of the sub-exposure to plot
        ch : str
            channel name
        out_dir : str
            output directory name
        """
        title = (
            f"{ch} - num {i} - time {format_time(time_line[i])}"
            f" - integration time {format_time(integration_times[i])}"
        )
        self.save_frame(exposures[i], title, os.path.join(out_dir, f"{ch}_se_{i}.png"))

    def load_ndrs(
        self, ch: str, f: h5py.File
    ) -> tuple[np.ndarray, u.Quantity, u.Quantity, int]:
        """
        It loads the channel sub-exposures from the input file:

        Parameters
        ----------
        ch: str
            channel name
        f: :class:`h5py.File`
            input file

        Returns
        -------
        np.ndarray
            sub-exposures array
        u.Quantity
            temporal array
        u.Quantity
            array for the integration times
        int
            number of exposures per ramp
        """
        file_path = os.path.join("channels/", ch)
        se = f[os.path.join(file_path, "SubExposures")]
        exposures = se["data"]
        time_line = se["time"][()] * u.Unit(se["time_units"][()].decode("utf-8"))
        integration_times = se["metadata"]["integration_times"]["value"][()] * u.Unit(
            se["metadata"]["integration_times"]["unit"][()].decode("utf-8")
        )
        params = dict(f[os.path.join(file_path, "reading_scheme_params")])
        n_subexposures_per_groups = params["n_NRDs_per_group"][()]
        n_groups_per_ramp = params["n_GRPs"][()]
        n_exposure_per_ramp = n_subexposures_per_groups * n_groups_per_ramp
        self.debug(f"SubExposures loaded from {ch}")

        return exposures, time_line, integration_times, n_exposure_per_ramp

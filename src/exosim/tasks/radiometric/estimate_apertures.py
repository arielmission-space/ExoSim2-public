import numpy as np
from astropy.table import QTable
from scipy.interpolate import interp1d

import exosim.utils.aperture as aperture
from exosim.tasks.task import Task

AUTO_MODES = ("full", "elliptical", "rectangular", "bin")


class ApertureConfigurationError(ValueError, OSError):
    """
    A wrong aperture description: an unsupported or missing mode, or a mode
    that needs the wavelength grid without one.

    It is a :class:`ValueError`, since the problem is a value in the
    configuration. It is also an :class:`OSError`, the exception raised before,
    so that code catching ``OSError`` keeps working.
    """


class EstimateApertures(Task):
    """
    It returns the sizes of the apertures to perform photometry for :func:`photutils.aperture.aperture_photometry`.
    The details of the apertures depends on the configurations set by the user.

    Returns
    --------
    astropy.table.QTable:

    Raises
    --------
    TypeError:
        if the output is not :class:`~astropy.table.QTable`

    Notes
    -----
    This is a default class with standardised inputs and outputs.
    The user can load this class and overwrite the "model" method
    to implement a custom Task to replace this.
    """

    def __init__(self):
        """
        Parameters
        --------------
        table: :class:`astropy.table.QTable`
            wavelength table with bin edge
        focal_plane:
            focal plane
            Default is 'wl_solution`.
        wl_grid: (optional)
            focal plane wavelength solution
        description: dict (optional)
            channel description


        """
        self.add_task_param("table", "wavelength table with bin edges")
        self.add_task_param("focal_plane", "focal plane")
        self.add_task_param("wl_grid", "focal plane wavelength solution", None)
        self.add_task_param("description", "channel description", None)
        self.add_task_param("auto_mode", "automatic aperture mode", None)

    def execute(self):
        self.debug("performing aperture photometry")
        table = self.get_task_param("table")
        wl_grid = self.get_task_param("wl_grid")
        focal_plane = self.get_task_param("focal_plane")
        description = self.get_task_param("description")

        new_tab = self.model(table, focal_plane, description, wl_grid)

        if not isinstance(new_tab, QTable):
            self.error("wrong output format")
            raise TypeError("wrong output format")

        required_columns = [
            "spectral_center",
            "spectral_size",
            "spatial_center",
            "spatial_size",
            "aperture_shape",
            "aperture_size",
        ]
        for col in required_columns:
            if col not in new_tab.colnames:
                self.error(f"missing required column: {col}")
                raise KeyError(f"missing required column: {col}")

        self.set_output(new_tab)

    def model(self, table, focal_plane, description, wl_grid):
        """
        It returns the sizes of the apertures to perform photometry for :func:`photutils.aperture.aperture_photometry`.
        The default methods to estimate the aperture are the following and these are also the keywords required for the `description` dictionary.

        + spatial_mode: str
            aperture in spatial direction. If `column` the aperture spatial length is the full pixel column in the array.
            Default is `column`.
        + spectral_mode: str
            aperture in spectral direction. If `row` the aperture is spectral length is the full pixel row of the array.
            If `wl_solution` the spectral size is the same of the spectral bin in the input table.
            Default is 'wl_solution`.
        + auto_mode: str
            automatic aperture mode. The dictionary must contains two keywords.
            The `mode` keyword should be a str: if `rectangular` then :func:`~exosim.utils.aperture.find_rectangular_aperture` is used;
            if `elliptical` then :func:`~exosim.utils.aperture.find_elliptical_aperture` is used;
            if `bin` then :func:`~exosim.utils.aperture.find_bin_aperture` is used;
            if `full` then the full array is integrated.
        + Ene: float
            The `EnE` keyword should be a float and represents the Encircled Energy to include in the aperture.


        Parameters
        --------------
        table: :class:`astropy.table.QTable`
            wavelength table with bin edge
        focal_plane:
            focal plane
        description: dict
            dictionary containing the aperture photometry description

        Returns
        --------
        astropy.table.QTable:

        Raises
        ------
        ApertureConfigurationError
            if a mode is unsupported or missing, or if ``wl_solution`` or the
            ``bin`` mode is asked without a wavelength grid
        """

        n_bins = table["wavelength"].size
        shape = None
        # where the focal plane puts the PSF, for the apertures centred on it;
        # the modes that take a whole row or column cover every pixel instead
        psf_x, psf_y = aperture.psf_centre(focal_plane.shape)

        # spectral settings
        if "spectral_mode" in description:
            if description["spectral_mode"] == "row":
                self.debug("spectral mode: row")
                wlc, dwl = aperture.whole_axis(focal_plane.shape[1])
                wlc, dwl = [wlc] * n_bins, [dwl] * n_bins
                shape = "rectangular"

            elif description["spectral_mode"] == "wl_solution":
                self.debug("computing wavelength solution")

                if wl_grid is None:
                    self.error("wavelength grid required for wavelength solution mode")
                    raise ApertureConfigurationError(
                        "wavelength grid required for wavelength solution mode"
                    )

                wl_sol = interp1d(
                    wl_grid,
                    np.arange(0, focal_plane.shape[1]),
                    fill_value="extrapolate",
                )
                wlc = wl_sol(table["wavelength"])
                wld = wl_sol(table["left_bin_edge"])
                wlu = wl_sol(table["right_bin_edge"])
                dwl = abs(wlu - wld)
                shape = "rectangular"

            else:
                self.error("Unsupported spectral mode")
                raise ApertureConfigurationError("Unsupported spectral mode")

        # spatial settings
        if "spatial_mode" in description:
            if description["spatial_mode"] == "column":
                self.debug("spatial mode: column")
                spc, dsp = aperture.whole_axis(focal_plane.shape[0])
                spc, dsp = [spc] * n_bins, [dsp] * n_bins
                shape = "rectangular"
            else:
                self.error("Unsupported spatial mode")
                raise ApertureConfigurationError("Unsupported spatial mode")

        # automatic settings
        if "auto_mode" in description:
            if description["auto_mode"] not in AUTO_MODES:
                msg = (
                    f"Unsupported auto_mode {description['auto_mode']!r}: "
                    f"use one of {', '.join(AUTO_MODES)}"
                )
                self.error(msg)
                raise ApertureConfigurationError(msg)

            if description["auto_mode"] == "full":
                wlc, dwl = aperture.whole_axis(focal_plane.shape[1])
                spc, dsp = aperture.whole_axis(focal_plane.shape[0])
                wlc, dwl = [wlc] * n_bins, [dwl] * n_bins
                spc, dsp = [spc] * n_bins, [dsp] * n_bins
                shape = "rectangular"

            if description["auto_mode"] == "elliptical":
                ene = description["EnE"]
                sizes, _surf, _ene = aperture.find_elliptical_aperture(focal_plane, ene)
                wlc = [psf_x] * n_bins
                dwl = [sizes[0]] * table["wavelength"].size
                spc = [psf_y] * n_bins
                dsp = [sizes[1]] * table["wavelength"].size
                shape = "elliptical"

            if description["auto_mode"] == "rectangular":
                ene = description["EnE"]
                sizes, _surf, _ene = aperture.find_rectangular_aperture(
                    focal_plane, ene
                )
                wlc = [psf_x] * n_bins
                dwl = [sizes[1]] * table["wavelength"].size
                spc = [psf_y] * n_bins
                dsp = [sizes[0]] * table["wavelength"].size
                shape = "rectangular"

            if description["auto_mode"] == "bin":
                ene = description["EnE"]

                if wl_grid is None:
                    self.error("wavelength grid required for bin mode")
                    raise ApertureConfigurationError(
                        "wavelength grid required for bin mode"
                    )

                wl_sol = interp1d(
                    wl_grid,
                    np.arange(0, focal_plane.shape[1]),
                    fill_value="extrapolate",
                )
                wlc = wl_sol(table["wavelength"])
                wld = wl_sol(table["left_bin_edge"])
                wlu = wl_sol(table["right_bin_edge"])
                dwl = abs(wlu - wld)
                spc = [psf_y] * n_bins
                dsp = [1] * table["wavelength"].size
                shape = "rectangular"

                self.debug("estimating apertures for spectral bins")
                for i in range(wlc.size):
                    size, _surf, _ene = aperture.find_bin_aperture(
                        focal_plane,
                        ene,
                        spatial_with=dwl[i],
                        center=(wlc[i], spc[i]),
                    )
                    dsp[i] *= size

        if shape is None:
            msg = (
                "no aperture mode in the description: give spectral_mode and "
                "spatial_mode, or auto_mode"
            )
            self.error(msg)
            raise ApertureConfigurationError(msg)

        # area of the aperture of each bin, in pixels
        if shape == "rectangular":
            aperture_size = np.array(dwl) * np.array(dsp)
        else:
            # dwl and dsp are the semi-axes (a, b) of the photutils EllipticalAperture
            aperture_size = np.pi * np.array(dwl) * np.array(dsp)

        new_tab = QTable()
        new_tab["spectral_center"] = wlc
        new_tab["spectral_size"] = dwl
        new_tab["spatial_center"] = spc
        new_tab["spatial_size"] = dsp
        new_tab["aperture_shape"] = shape
        new_tab["aperture_size"] = aperture_size

        return new_tab

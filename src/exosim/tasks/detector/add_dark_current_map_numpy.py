import numpy as np

from exosim.utils.checks import check_units

from .add_constant_dark_current import AddConstantDarkCurrent


class AddDarkCurrentMapNumpy(AddConstantDarkCurrent):
    """
    It adds a dark current map to the array.
    The map must be indicated under the `dc_map_filename` keyword.
    The dark current is loaded from a NPY format file (see `numpy documentation <https://numpy.org/devdocs/reference/generated/numpy.lib.format.html>`_.).
    It is added by :class:`~exosim.tasks.detector.add_constant_dark_current.AddConstantDarkCurrent`;
    this class only reads the map.
    """

    def dark_current(self, parameters, subexposures):
        """
        Map of the dark current rate.

        Parameters
        ----------
        parameters: dict
            channel parameters dictionary, with ``dc_map_filename`` under
            ``detector``
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal

        Returns
        -------
        :class:`~astropy.units.Quantity`
            one rate per pixel, in ct/s

        Raises
        ------
        OSError
            if the map does not have the shape of a sub-exposure
        """
        dc_file = parameters["detector"]["dc_map_filename"]
        dc = np.load(dc_file)
        dc = check_units(dc, "ct/s", force=True)

        if dc.shape != subexposures.dataset[0].shape:
            self.error(
                f"wrong shape: expected {subexposures.dataset[0].shape} but got {dc.shape}"
            )
            raise OSError("Map dimensions do not match signal shape")
        self.info("dark current map loaded")
        return dc

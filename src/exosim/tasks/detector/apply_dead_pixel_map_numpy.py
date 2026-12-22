import numpy as np

from exosim.output import Output

from .apply_dead_pixel_map import ApplyDeadPixelsMap


class ApplyDeadPixelMapNumpy(ApplyDeadPixelsMap):
    """
    It masks the dead pixel in the array given a numpy map.
    The input must be a NPY format file (see `numpy documentation <https://numpy.org/devdocs/reference/generated/numpy.lib.format.html>`_) containing a boolean map marking with True the dead pixels.
    The map should be indicated under ``dp_map_filename`` keyword.
    The map is applied by :class:`~exosim.tasks.detector.apply_dead_pixel_map.ApplyDeadPixelsMap`;
    this class only reads it.
    """

    def alive_pixels_map(self, subexposures, parameters, output):
        """
        Map of the pixels that work, from a NPY map of the dead ones.

        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        parameters: dict
            channel parameters dictionary, with ``dp_map_filename`` under
            ``detector``: a map that is True (or 1) for a dead pixel
        output: :class:`~exosim.output.output.Output` (optional)
            where the map of dead pixels is stored, as ``dead_pixel_map``

        Returns
        -------
        :class:`~numpy.ndarray`
            1 for a working pixel, 0 for a dead one
        """
        dead_map = np.load(parameters["detector"]["dp_map_filename"])

        if output and issubclass(output.__class__, Output):
            out_grp = output.create_group("dead_pixel_map")
            out_grp.write_array("dead_pixel_map", dead_map)

        return np.invert(dead_map.astype(bool)).astype(int)

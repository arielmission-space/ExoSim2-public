import numpy as np

from exosim.utils.checks import check_units

from .add_read_noise import AddNormalReadNoise


class AddReadNoiseMapNumpy(AddNormalReadNoise):
    """
    This Task simulates the read noise as a normal distribution which parameters can be defined with a map indicated in the configuration file under `read_noise_filename` keyword.
    The input must be a NPY format file (see `numpy documentation <https://numpy.org/devdocs/reference/generated/numpy.lib.format.html>`_) containing the map of the distribution standard deviation for each pixel.

    A different realisations of the same distribution is added to each pixel of each sub-exposure.
    If an output group is provided, it saves all the random seeds used.
    The noise is added by :class:`~exosim.tasks.detector.add_read_noise.AddNormalReadNoise`;
    this class only reads the map.

    """

    def read_noise_sigma(self, parameters, subexposures):
        """
        Map of the standard deviation of the read noise, in counts.

        Parameters
        ----------
        parameters: dict
            channel parameters dictionary, with ``read_noise_filename`` under
            ``detector``
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal

        Returns
        -------
        :class:`~numpy.ndarray`
            one sigma per pixel, in counts

        Raises
        ------
        OSError
            if the map does not have the shape of a sub-exposure
        """
        read_noise_file = parameters["detector"]["read_noise_filename"]
        read_noise_sigma = np.load(read_noise_file)
        read_noise_sigma = check_units(read_noise_sigma, "ct", force=True)

        if read_noise_sigma.shape != subexposures.dataset[0].shape:
            self.error(
                f"wrong shape: expected {subexposures.dataset[0].shape} but got {read_noise_sigma.shape}"
            )
            raise OSError("Map dimensions do not match signal shape")
        return read_noise_sigma.value

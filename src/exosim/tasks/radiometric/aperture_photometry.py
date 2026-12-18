import numpy as np
from photutils.aperture import EllipticalAperture, RectangularAperture

from exosim.tasks.task import Task
from exosim.utils import check_units

try:  # photutils >= 3.1
    from photutils.aperture import AperturePhotometry as _PhotutilsPhotometry
except ImportError:  # pragma: no cover - older photutils
    _PhotutilsPhotometry = None


def aperture_sum(data, aperture):
    """
    Sum of ``data`` inside one aperture, with the exact overlap of every pixel.

    It gives the ``aperture_sum`` of
    :func:`photutils.aperture.aperture_photometry`, which is deprecated since
    photutils 3.1, without building its table: for a spectrometer that is one
    table per spectral bin, and the tables took most of the photometry time.
    With photutils 3.1 or later it uses
    :class:`photutils.aperture.AperturePhotometry`, before that
    :meth:`~photutils.aperture.PixelAperture.do_photometry`. Both use the
    ``exact`` method, as :func:`~photutils.aperture.aperture_photometry` does
    by default.

    Parameters
    ----------
    data: :class:`numpy.ndarray`
        2D image, without units
    aperture: :class:`photutils.aperture.PixelAperture`
        one aperture

    Returns
    -------
    float
        the sum, in the units of ``data``

    Examples
    --------
    >>> from photutils.aperture import RectangularAperture
    >>> aperture_sum(
    ...     np.ones((10, 10)), RectangularAperture((4.5, 4.5), 2, 3)
    ... )
    6.0
    """
    if _PhotutilsPhotometry is not None:
        return float(np.atleast_1d(_PhotutilsPhotometry(data, aperture).flux)[0])
    return float(aperture.do_photometry(data)[0][0])


class AperturePhotometry(Task):
    """
    It performs the aperture photometry with photutils (see :func:`aperture_sum`).

    The details of the aperture strongly depends on the configurations set by the user.

    """

    def __init__(self):
        """
        Parameters
        --------------
        table: :class:`astropy.table.QTable`
            wavelength table with bin edge
        focal_plane:
            focal plane
        """
        self.add_task_param(
            "table", "wavelength table with bin edges and aperture sizes"
        )
        self.add_task_param("focal_plane", "focal plane")

    def execute(self):
        self.debug("performing aperture photometry")
        table = self.get_task_param("table")
        focal_plane = self.get_task_param("focal_plane")

        aperture_shapes = {
            "rectangular": RectangularAperture,
            "elliptical": EllipticalAperture,
        }

        values = getattr(focal_plane, "value", focal_plane)
        photometry = []
        for i in range(table["wavelength"].size):
            # wavelength position estimated from the focal plane wavelength solution
            center_spectral = table["spectral_center"][i]
            spectral_size = table["spectral_size"][i]
            spatial_size = table["spatial_size"][i]
            center_spatial = table["spatial_center"][i]
            shape = table["aperture_shape"][i]

            aper = aperture_shapes[shape](
                (center_spectral, center_spatial),
                spectral_size,
                spatial_size,
            )

            photometry.append(aperture_sum(values, aper))

        photometry = np.array(photometry)
        photometry = check_units(photometry, focal_plane.unit, force=True)

        self.set_output(photometry)

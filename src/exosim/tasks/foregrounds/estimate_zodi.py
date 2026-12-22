import astropy.units as u
import numpy as np
from astropy.modeling.physical_models import BlackBody

import exosim.models.signal as signal
import exosim.utils.checks as checks
from exosim.tasks.task import Task


class EstimateZodi(Task):
    """
    It estimate the zodiacal radiance in the target direction for a specific wavelength range

    Returns
    -------
    :class:`~exosim.models.signal.Radiance`
        zodiacal radiance

    Examples
    --------
    >>> estimateZodi = EstimateZodi()
    >>> wavelength = (
    ...     np.logspace(np.log10(0.45), np.log10(2.2), 6000) * u.um
    ... )
    >>> zodi = estimateZodi(
    ...     wavelength=wavelength, zodiacal_factor=1
    ... )

    or, given the pointing direction

    >>> zodi = self.estimateZodi(
    ...     wavelength=wavelength,
    ...     coordinates=(90 * u.deg, -66 * u.deg),
    ... )

    """

    def __init__(self):
        """
        Parameters
        -----------
        wavelength: :class:`~numpy.ndarray` or :class:`~astropy.units.Quantity`
                wavelength grid. If no units are attached is considered as expressed in `um`
        zodiacal_factor: float
            zodiacal model multiplicative factor
        coordinates: (float, float), (:class:`~astropy.units.Quantity`, :class:`~astropy.units.Quantity`) or str
            pointing coordinates as (ra, dec), in degrees when no units are
            attached. The string form, ``"(ra, dec)"``, is the one read from
            an XML file.
        zodi_map: str
            map file containing the zodiacal coefficients per sky positions. A default map is included in ExoSim,
            that contains the coefficients fitted over Kelsall et al. 1998 model.
        """
        self.add_task_param("wavelength", "wavelength range to investigate")
        self.add_task_param("zodiacal_factor", "zodiacal multiplicative factor", None)
        self.add_task_param("coordinates", "pointing direction", None)
        self.add_task_param(
            "zodi_map",
            " map file containing the zodiacal coefficients per sky positions",
            None,
        )

    def execute(self):
        self.info("estimating zodiacal foreground")
        wl = self.get_task_param("wavelength")
        zodiacal_factor = self.get_task_param("zodiacal_factor")
        coordinates = self.get_task_param("coordinates")
        zodi_map = self.get_task_param("zodi_map")

        wl = checks.check_units(wl, u.um, self)

        if coordinates:
            zodiacal_factor = self.zodiacal_fit_direction(coordinates, zodi_map)

        rad = self.model(zodiacal_factor, wl)
        self.debug(f"zodical radiance: {rad.data}")

        self.set_output(rad)

    def model(self, a, wl):
        r"""
        The used zodiacal model is based on the zodiacal light model presented in Glasse et al. 2010,
        with the coefficients of Mugnai et al. (2020), eq. 2

        .. math::

            I_{zodi}(\lambda) = a \left( 3.5 \cdot 10^{-14} BB(\lambda, 5500 \, K) + 3.58 \cdot 10^{-8} BB(\lambda, 270 \, K) \right)

        where :math:`BB(\lambda, T)` is the Planck black body law and :math:`a` is the fitted coefficient.

        Parameters
        ----------
        a: float
            zodiacal multiplicative factor. Default is 0.
        wl: :class:`~numpy.ndarray` or :class:`~astropy.units.Quantity`
            wavelength grid. If no units are attached is considered as expressed in `um`

        Returns
        -------
        :class:`~exosim.models.signal.Radiance`
            zodiacal radiance

        """
        if not a:
            a = 0
        units = u.W / (u.m**2 * u.um * u.sr)
        bb_1 = BlackBody(5500.0 * u.K)
        bb_1 = bb_1(wl).to(u.W / u.m**2 / u.sr / u.um, u.spectral_density(wl))
        bb_2 = BlackBody(270.0 * u.K)
        bb_2 = bb_2(wl).to(u.W / u.m**2 / u.sr / u.um, u.spectral_density(wl))

        zodi_emission = a * (3.5e-14 * bb_1 + 3.58e-8 * bb_2).to(units)
        return signal.Radiance(wl, zodi_emission)

    def zodiacal_fit_direction(self, coordinates, zodi_map=None):
        r"""
        In this case the :math:`A` coefficient is selected by a precompiled grid.
        The grid has been estimated by fitting our model with Kelsall et al. (1998) data.
        The coefficient of the map point nearest to the pointing on the sky is used,
        with no interpolation: the default map has a point every degree.

        A custom map can be provided, to replace the default one, as long as it matches the format.

        Parameters
        ----------
        coordinates: (float, float), (:class:`~astropy.units.Quantity`, :class:`~astropy.units.Quantity`) or str
            pointing coordinates as (ra, dec), in degrees when no units are
            attached. The string form, ``"(ra, dec)"``, is the one read from
            an XML file.
        zodi_map: str (optional)
            map file containing the zodiacal coefficients per sky positions. A default map is included in ExoSim,
            that contains the coefficients fitted over Kelsall et al. 1998 model.

        Returns
        -------
        float
            zodiacal factor for Glasse et al. 2010 zodiacal model

        """
        import os
        from pathlib import Path

        from astropy.io.misc.hdf5 import read_table_hdf5

        ra_input, dec_input = _coordinates_in_degrees(coordinates)

        if zodi_map:
            zodi_map_file = zodi_map
        else:
            dir_path = Path(os.path.dirname(os.path.realpath(__file__)))
            i = 0
            while (
                "data" not in [d.stem for d in dir_path.iterdir() if d.is_dir()]
                and i <= 10
            ):
                dir_path = dir_path.parent
                i += 1
            if i > 10:
                self.error("default zodi map file not found")
                raise OSError("default zodi map file not found")
            data_path = os.path.join(dir_path.absolute().as_posix(), "data")
            zodi_map_file = os.path.join(data_path, "Zodi_map.hdf5")
            self.debug(f"map data:{zodi_map_file}")

        try:
            zodi_table = read_table_hdf5(zodi_map_file)
            self.debug(zodi_table)
            idx = _nearest_sky_point(
                ra_input,
                dec_input,
                np.asarray(zodi_table["ra_icrs"]),
                np.asarray(zodi_table["dec_icrs"]),
            )
            # TODO implement an interpolator
            self.debug(f"selected line {idx}")
            self.debug(zodi_table[idx])
            return zodi_table["zodi_coeff"][idx]

        except OSError:
            self.error("Zodi map file not found")
            raise OSError("Zodi map file not found") from None


def _coordinates_in_degrees(coordinates):
    """
    Read a pointing as (ra, dec) in degrees.

    Parameters
    ----------
    coordinates: (float, float), (:class:`~astropy.units.Quantity`, :class:`~astropy.units.Quantity`) or str
        the pointing. Numbers without units are taken as degrees. A string
        such as ``"(90.0, -66.5)"`` is what the XML loader gives for
        ``<coordinates> (90.0, -66.5) </coordinates>``.

    Returns
    -------
    (float, float)
        right ascension and declination in degrees.

    Raises
    ------
    TypeError
        if the coordinates are not two angles.

    Examples
    --------
    >>> _coordinates_in_degrees("(90.0, -66.5)")
    (90.0, -66.5)
    >>> _coordinates_in_degrees((1 * u.rad, 0 * u.deg))[0]
    57.29577951308232
    """
    if isinstance(coordinates, str):
        coordinates = coordinates.strip().strip("()[]").split(",")
    try:
        ra, dec = coordinates
        return (
            float(u.Quantity(ra, u.deg).to_value(u.deg)),
            float(u.Quantity(dec, u.deg).to_value(u.deg)),
        )
    except (TypeError, ValueError, u.UnitsError) as err:
        raise TypeError(
            f"zodiacal coordinates must be (ra, dec) in degrees, got {coordinates!r}"
        ) from err


def _nearest_sky_point(ra, dec, map_ra, map_dec):
    """
    Index of the map point nearest to (ra, dec) on the sky.

    The distance is the angle between the two directions, so the search is
    right across RA 0/360 deg and near the poles, where a degree in RA is a
    small angle on the sky.

    Parameters
    ----------
    ra, dec: float
        pointing, in degrees.
    map_ra, map_dec: :class:`~numpy.ndarray`
        map points, in degrees.

    Returns
    -------
    int
        index of the nearest map point.

    Examples
    --------
    >>> int(
    ...     _nearest_sky_point(
    ...         0.05,
    ...         0.0,
    ...         np.array([359.9, 10.0]),
    ...         np.array([0.0, 0.0]),
    ...     )
    ... )
    0
    """
    ra, dec = np.radians(ra), np.radians(dec)
    map_ra, map_dec = np.radians(map_ra), np.radians(map_dec)
    # cosine of the angle between the two directions: the largest is the nearest
    cos_angle = np.sin(dec) * np.sin(map_dec) + np.cos(dec) * np.cos(map_dec) * np.cos(
        map_ra - ra
    )
    return int(np.argmax(cos_angle))

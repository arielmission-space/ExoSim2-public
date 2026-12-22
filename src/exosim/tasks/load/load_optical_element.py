import numpy as np
from astropy import units as u
from astropy.modeling.physical_models import BlackBody

from exosim.models import signal as signal
from exosim.tasks.task import Task
from exosim.utils import checks as checks
from exosim.utils.process_cache import (
    ProcessCache,
    cache_option,
    content_digest,
    file_signature,
)

# Ariel's payload has 46 different elements, about 13 MB in all
OPTICAL_ELEMENT_CACHE_ENTRIES = 512
OPTICAL_ELEMENT_CACHE_MAX_BYTES = 1 << 27

_CACHE = ProcessCache(size=lambda element: sum(s.data.nbytes for s in element))


def clear_optical_element_cache():
    """Empties the cache of optical elements of this process and its counters."""
    _CACHE.clear()


def optical_element_cache_info() -> dict:
    """Entries, bytes, hits and misses of the cache of this process."""
    return _CACHE.info()


class LoadOpticalElement(Task):
    """
    Abstract class to load an optical element and returns the element self emission
    and it optical efficiency.


    Returns
    --------
    :class:`~exosim.models.signal.Radiance`
        optical element radiance
    :class:`~exosim.models.signal.Dimensionless`
        optical element efficiency

    Raises
    ------
    TypeError:
        if the outputs are not the right :class:`~exosim.models.signal.Signal` subclasses


    Notes
    -----
    This is a default class with standardised inputs and outputs.
    The user can load this class and overwrite the "model" method
    to implement a custom Task to replace this.

    An element does not depend on the target, so its radiance and efficiency
    are kept in memory (up to :data:`OPTICAL_ELEMENT_CACHE_MAX_BYTES` per
    process) and an element with the same inputs is not computed again: the
    same parameters, tables included, on the same grids, and the same data
    files (:meth:`data_files`). Each call returns its own copy.
    ``<cache>False</cache>`` in the element computes it every time.

    A class written by the user is not cached, because its model may depend on
    something else. It can opt in with ``cacheable = True`` in its own body,
    if the model depends only on the inputs and on :meth:`data_files`.
    """

    #: whether equal inputs always give the same element. It is not inherited:
    #: only the value set in the body of the class itself counts.
    cacheable = True

    def __init__(self):
        """
        Parameters
        __________
        parameters: dict
            dictionary contained the optical element parameters. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        wavelength: :class:`~astropy.units.Quantity`
            wavelength grid.
        time: :class:`~astropy.units.Quantity`
            time grid
        """

        self.add_task_param("parameters", "optical element parameters dict")
        self.add_task_param("wavelength", "wavelength grid")
        self.add_task_param("time", "time grid")

    def execute(self):
        parameters = self.get_task_param("parameters")
        wl = self.get_task_param("wavelength")
        tt = self.get_task_param("time")

        key = self._cache_key(parameters, wl, tt)
        if key is None:
            self.set_output(list(self._load(parameters, wl, tt)))
            return
        element = _CACHE.get(
            key,
            lambda: self._load(parameters, wl, tt),
            OPTICAL_ELEMENT_CACHE_ENTRIES,
            OPTICAL_ELEMENT_CACHE_MAX_BYTES,
        )
        # copies: the caller multiplies the radiance and sets its metadata
        self.set_output([s.copy() for s in element])

    def data_files(self, parameters) -> list:
        """
        The files read by :meth:`model`. If one of them changes, the element
        is loaded again. None by default: the table of the element is already
        in ``parameters["data"]``.

        Parameters
        ----------
        parameters: dict
            parameters of the element

        Returns
        -------
        list of str
            paths of the files
        """
        return []

    def _cache_key(self, parameters, wl, tt):
        """Key of the element in the cache, ``None`` if it is not cached."""
        if not cache_option(parameters.get("cache", True), "<cache>"):
            return None
        if not vars(type(self)).get("cacheable", False):
            return None
        files = [file_signature(f) for f in self.data_files(parameters)]
        digest = content_digest([parameters, wl, tt, files])
        return None if digest is None else (type(self), digest)

    def _load(self, parameters, wl, tt):
        """Runs :meth:`model` and checks its output."""
        radiance, efficiency = self.model(parameters=parameters, wavelength=wl, time=tt)

        # checking output
        if not isinstance(radiance, signal.Radiance):
            self.error("wrong output format")
            raise TypeError("wrong output format")
        if not isinstance(efficiency, signal.Dimensionless):
            self.error("wrong output format")
            raise u.UnitConversionError("wrong output format")

        return radiance, efficiency

    def model(self, parameters, wavelength, time):
        r"""
        It loads the indicated columns from the data file.

        If emissivity and temperature are provided the radiance is estimated as

        .. math::

            I_{surf}(\lambda) = \epsilon \cdot BB(\lambda, T)

        where :math:`\epsilon` is the indicated emissivity and :math:`BB(\lambda, T)` is the Planck black body law.


        Parameters
        ----------
        parameters: dict
            dictionary contained the sources parameters. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        wavelength: :class:`~astropy.units.Quantity`
            wavelength grid.
        time: :class:`~astropy.units.Quantity`
            time grid.

        Returns
        --------
        :class:`~exosim.models.signal.Radiance`
            optical element radiance
        :class:`~exosim.models.signal.Dimensionless`
            optical element efficiency

        """

        # load efficiency if provided
        if "efficiency_key" in parameters:
            efficiency = self._get_data(
                parameters,
                wavelength,
                time,
                "efficiency_key",
                signal.Dimensionless,
            )
        # else we set it to 1
        else:
            efficiency = signal.Dimensionless(
                spectral=wavelength, data=np.ones(len(wavelength))
            )
            efficiency.temporal_rebin(time)

        # load radiance if provided
        if "radiance_key" in parameters:
            radiance = self._get_data(
                parameters, wavelength, time, "radiance_key", signal.Radiance
            )
        # else we estimate it
        else:
            try:
                # if temperature is provided, we estimate the emission
                t_key = checks.find_key(
                    parameters.keys(), ["T", "temperature", "Temperature"]
                )
                T = parameters[t_key]
                T = checks.check_units(T, u.K)
                bb = BlackBody(T)
                bb_ = bb(wavelength).to(
                    u.W / u.m**2 / u.sr / u.um,
                    u.spectral_density(wavelength),
                )
            except KeyError:
                # if temperature is not provided, we consider zero emission
                bb_ = np.zeros(wavelength.size)

            radiance = signal.Radiance(spectral=wavelength, data=bb_)

            # load emissivity if provided
            if "emissivity_key" in parameters:
                emissivity = self._get_data(
                    parameters,
                    wavelength,
                    time,
                    "emissivity_key",
                    signal.Dimensionless,
                )
                radiance *= emissivity

        self.debug(f"radiance: {radiance.data}")

        return radiance, efficiency

    def _get_data(self, parameters, wl, tt, read_key, signal_type):
        # look for wavelength dependent data
        parsed_data = parameters["data"]
        self.debug("found emissivity file")

        wl_k = parameters["wavelength_key"]
        parsed_wl = checks.check_units(parsed_data[wl_k], "um")
        data_key = parameters[read_key]

        extracted_data = signal_type(
            spectral=parsed_wl, data=parsed_data[data_key].data
        )

        extracted_data.spectral_rebin(wl)
        extracted_data.temporal_rebin(tt)

        self.debug(f"emissivity: {extracted_data.data}")
        return extracted_data

import h5py

from exosim.models import signal as signal
from exosim.tasks.load.load_optical_element import LoadOpticalElement
from exosim.utils import checks as checks


class LoadOpticalElementHDF5(LoadOpticalElement):
    """
    Class to load an optical element and return its radiance and efficiency using data from an HDF5 file.

    This class inherits from LoadOpticalElement and overrides the `_get_data` method to use an HDF5 file
    for the optical element data.

    Each curve (``efficiency_key``, ``emissivity_key``, ``radiance_key``) is read by default from
    ``hdf5_file``, group ``group_key``, with the wavelengths in ``wavelength_key``. A single curve can
    be taken from another source by prefixing these three keys with the curve name: for example
    ``emissivity_group_key`` reads the emissivity from another group of the same file, and
    ``emissivity_hdf5_file`` and ``emissivity_wavelength_key`` from another file. Keys that are not
    overridden keep the shared value. This lets an element mix sources, such as a mirror whose
    reflectivity is in its own group of the MPDB file and whose emissivity is that of another mirror.

    Examples
    --------
    A telescope mirror with its own reflectivity and the emissivity of ``ta/m2``:

    >>> parameters = {
    ...     "hdf5_file": "mpdb.hdf5",
    ...     "group_key": "ta/m1",
    ...     "wavelength_key": "wavelength",
    ...     "efficiency_key": "reflectivity.eol",
    ...     "emissivity_key": "emissivity",
    ...     "emissivity_group_key": "ta/m2",
    ...     "temperature": 60 * u.K,
    ... }  # doctest: +SKIP
    >>> radiance, efficiency = LoadOpticalElementHDF5().model(
    ...     parameters, wl, tt
    ... )  # doctest: +SKIP

    Returns
    --------
    :class:`~exosim.models.signal.Radiance`
        optical element radiance
    :class:`~exosim.models.signal.Dimensionless`
        optical element efficiency
    """

    cacheable = True

    def __init__(self):
        super().__init__()
        self.set_log_name()  # Ensure that the logger is properly initialized

    def data_files(self, parameters) -> list:
        """
        The HDF5 files of the curves of the element.

        Parameters
        ----------
        parameters: dict
            parameters of the element

        Returns
        -------
        list of str
            paths of the files

        Examples
        --------
        >>> LoadOpticalElementHDF5().data_files(
        ...     {"hdf5_file": "a.h5", "emissivity_hdf5_file": "b.h5"}
        ... )
        ['a.h5', 'b.h5']
        """
        return [v for k, v in parameters.items() if str(k).endswith("hdf5_file")]

    def _get_data(self, parameters, wl, tt, key, signal_type):
        """
        Load wavelength-dependent data from an HDF5 file, handling multiple structures.

        The dataset named by ``parameters[key]`` is read from the source of
        that curve (see :meth:`_curve_source`), rebinned to ``wl`` and
        repeated over ``tt``.

        Parameters
        ----------
        parameters: dict
            dictionary containing the sources parameters.
        wl: :class:`~astropy.units.Quantity`
            wavelength grid.
        tt: :class:`~astropy.units.Quantity`
            time grid.
        key: str
            the parameter that names the dataset to read, such as
            ``"efficiency_key"`` or ``"emissivity_key"``.
        signal_type: :class:`~exosim.models.signal.Signal`
            type of the signal to create.

        Returns
        -------
        :class:`~exosim.models.signal.Signal`
            extracted data as the specified signal type

        Raises
        ------
        KeyError
            if the group, the dataset or its wavelengths are not in the file.
        """
        hdf5_file_path, group_key, wavelength_key = self._curve_source(parameters, key)
        read_key = parameters[key]

        with h5py.File(hdf5_file_path, "r") as hdf5_file:
            # Check if the group exists
            if group_key not in hdf5_file:
                raise KeyError(
                    f"Group '{group_key}' not found in HDF5 file '{hdf5_file_path}'"
                )

            group = hdf5_file[group_key]

            # Handle two possible structures
            if read_key in group and isinstance(group[read_key], h5py.Dataset):
                self.debug(
                    f"Reading data from dataset '{read_key}' in group '{group_key}'"
                )
                # Default structure: read_key and wavelength_key directly in group
                parsed_wl = checks.check_units(
                    group[wavelength_key][:], "um", force=True
                )
                parsed_data = group[read_key][:]
            elif read_key in group and isinstance(group[read_key], h5py.Group):
                self.debug(
                    f"Reading data from folder '{read_key}' in group '{group_key}'"
                )
                # Alternative structure: read_key as a folder containing datasets
                subgroup = group[read_key]
                if wavelength_key not in subgroup or read_key not in subgroup:
                    raise KeyError(
                        f"Datasets '{wavelength_key}' and '{read_key}' "
                        f"not found in folder '{read_key}' within group '{group_key}'"
                    )
                parsed_wl = checks.check_units(
                    subgroup[wavelength_key][:], "um", force=True
                )
                parsed_data = subgroup[read_key][:]
            else:
                raise KeyError(
                    f"Dataset or folder '{read_key}' not found in group '{group_key}'"
                )

        # Create and process the signal
        extracted_data = signal_type(spectral=parsed_wl, data=parsed_data)
        extracted_data.spectral_rebin(wl)
        extracted_data.temporal_rebin(tt)

        self.debug(f"Extracted data for key '{read_key}': {extracted_data.data}")
        return extracted_data

    @staticmethod
    def _curve_source(parameters, key):
        """
        Return the file, group and wavelength key to read one curve from.

        The curve name is ``key`` without its ``_key`` suffix (``emissivity``
        for ``emissivity_key``). ``<curve>_hdf5_file``, ``<curve>_group_key``
        and ``<curve>_wavelength_key`` take precedence over ``hdf5_file``,
        ``group_key`` and ``wavelength_key``, each on its own.

        Parameters
        ----------
        parameters: dict
            dictionary containing the sources parameters.
        key: str
            the parameter that names the curve, such as ``"emissivity_key"``.

        Returns
        -------
        tuple of str
            HDF5 file path, group key and wavelength dataset name.

        Raises
        ------
        KeyError
            if a source key is set neither for the curve nor for the element.

        Examples
        --------
        >>> LoadOpticalElementHDF5._curve_source(
        ...     {
        ...         "hdf5_file": "f.h5",
        ...         "group_key": "ta/m1",
        ...         "wavelength_key": "wl",
        ...         "emissivity_group_key": "ta/m2",
        ...     },
        ...     "emissivity_key",
        ... )
        ('f.h5', 'ta/m2', 'wl')
        """
        curve = key.removesuffix("_key")

        def pick(name):
            own = f"{curve}_{name}"
            return parameters[own] if own in parameters else parameters[name]

        return pick("hdf5_file"), pick("group_key"), pick("wavelength_key")

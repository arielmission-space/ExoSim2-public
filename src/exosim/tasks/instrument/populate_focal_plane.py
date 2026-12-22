from copy import deepcopy

import numpy as np
from numba import jit

import exosim.tasks.instrument as instrument
from exosim.tasks.task import Task
from exosim.utils.focal_plane_locations import locate_wavelength_windows
from exosim.utils.klass_factory import find_task
from exosim.utils.psf import create_psf


def explicit_psf_window(psf_options):
    """
    The PSF window given in the configuration, if any.

    The analytic PSF window can be set with ``size_x`` (spectral) and
    ``size_y`` (spatial), in focal-plane sub-pixels. The two go together: one
    without the other is refused, instead of failing later on the missing key.

    Parameters
    ----------
    psf_options : dict
        The ``psf`` section of the channel description.

    Returns
    -------
    list of int or None
        ``[size_y, size_x]``, in the order of the focal-plane axes (spatial,
        spectral), or ``None`` when neither is given.

    Raises
    ------
    ValueError
        If only one of ``size_x`` and ``size_y`` is given.

    Examples
    --------
    >>> explicit_psf_window(
    ...     {"shape": "Airy", "size_x": 9, "size_y": 7}
    ... )
    [7, 9]
    >>> explicit_psf_window({"shape": "Airy"}) is None
    True
    """
    given = [k for k in ("size_x", "size_y") if k in psf_options]
    if not given:
        return None
    if len(given) == 1:
        raise ValueError(
            f"the PSF window needs both size_x and size_y: only {given[0]} is given"
        )
    return [psf_options["size_y"], psf_options["size_x"]]


class PopulateFocalPlane(Task):
    """
    It populates the empty focal plane with monocromatic PSFs.

    Returns
    -------
    :class:`~exosim.models.signal.Signal`
        focal plane array populated
    """

    def __init__(self):
        """
        Parameters
        __________
        parameters: dict
            channel parameter dictionary. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        focal_plane: :class:`~exosim.models.signal.Signal`
            focal plane array (with time evolution)
        sources:  dict
            dictionary containing :class:`~exosim.models.signal.Sed`
        pointing: (:class:`astropy.units.Quantity`, :class:`astropy.units.Quantity`) (optional)
            telescope pointing direction, expressed ad a tuple of RA and DEC in degrees. Default is ``None``
        psf: :class:`numpy.ndarray` (optional)
            PSF array. Default is ``None``
        output: :class:`~exosim.output.output.Output` (optional)
            output file
        """

        self.add_task_param("parameters", "channel parameters dict")
        self.add_task_param("focal_plane", "focal plane")
        self.add_task_param("sources", "sources")
        self.add_task_param("psf", "psf array", None)
        self.add_task_param("output", "output file", None)
        self.add_task_param("pointing", "telescope pointing", None)

    def execute(self):
        parameters = self.get_task_param("parameters")
        focal_plane = self.get_task_param("focal_plane")
        sources = self.get_task_param("sources")
        output = self.get_task_param("output")
        psf = self.get_task_param("psf")
        pointing = self.get_task_param("pointing")

        # load the psf
        psf = self.load_psf(parameters, focal_plane, output) if psf is None else psf

        i0_, j0_ = locate_wavelength_windows(psf, focal_plane, parameters)

        if sources:
            for source in sources:
                self.info(f"populating focal plane with {source}")

                j0 = deepcopy(j0_)
                i0 = deepcopy(i0_)

                # applying pointing offset in units of sub pixels
                compute_offset = instrument.ComputeSourcesPointingOffset()
                offset_spectral, offset_spatial = compute_offset(
                    source=sources[source].metadata,
                    pointing=pointing,
                    parameters=parameters,
                )

                j0 += offset_spectral
                i0 += offset_spatial

                focal_plane.data = populate(
                    i0, j0, psf, focal_plane.data, sources[source].data
                )

            focal_plane.data_units = sources[source].data_units

        self.set_output([focal_plane, psf])

    @staticmethod
    def load_psf(parameters, focal_plane, output):
        """
        Loads the PSF as indicated in the configuration file or it creates them.
        It is shared with
        :class:`~exosim.tasks.instrument.populate_focal_plane_prf.PopulateFocalPlanePrf`,
        which calls it to store the PSF in the output file.

        Parameters
        ----------
        parameters: dict
            channel parameter dictionary. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        focal_plane: :class:`~exosim.models.signal.Signal`
            focal plane array (with time evolution)
        output: :class:`~exosim.output.output.Output` (optional)
            output file

        Returns
        -------
        :class:`~numpy.ndarray`
            four dimensional array: axis 0 is time, axis 1 is wavelength,
            axis 2 is spatial, axis 3 is spectral.


        """
        if "psf_task" in parameters["psf"]:
            psf_task = find_task(parameters["psf"]["psf_task"], instrument.LoadPsf)
            psf_instance = psf_task()
            psf, _ = psf_instance(
                filename=parameters["psf"]["filename"],
                parameters=parameters,
                wavelength=focal_plane.spectral * focal_plane.spectral_units,
                time=focal_plane.time * focal_plane.time_units,
                output=output,
            )
        # create the psf
        else:
            psf_options = parameters["psf"]
            nzero = psf_options.get("nzero", 4)
            focal_plane_shape = focal_plane.data[0].shape
            window = explicit_psf_window(psf_options)
            if window is not None:
                # explicit window, in sub-pixels: respected as given
                array_size = window
            elif "nzero" in psf_options:
                # explicit number of rings: the window is set by nzero
                array_size = None
            else:
                # default: a square window as large as the shorter side of the
                # (oversampled) focal plane, so that the light that falls on
                # the detector is not cut by the window. The window has an odd
                # number of samples (it is centred on the PSF) and it does not
                # exceed the focal plane.
                side = min(focal_plane_shape)
                side = side if side % 2 == 1 else side - 1
                array_size = [side, side]

            psf = create_psf(
                focal_plane.spectral * focal_plane.spectral_units,
                (parameters["Fnum_x"], parameters["Fnum_y"]),
                focal_plane.metadata["focal_plane_delta"],
                shape=parameters["psf"]["shape"].lower(),
                nzero=nzero,
                max_array_size=focal_plane_shape,
                array_size=array_size,
                name=parameters.get("value"),
            )
            psf = psf[np.newaxis, ...]
            psf = np.repeat(psf, focal_plane.time.size, axis=0)

            # store the psf
            if output is not None:
                output_group = output.create_group("psf")
                try:
                    output_group.write_array(
                        "psf_cube",
                        psf,
                        metadata={
                            "spatial fp_axis": 2,
                            "spectral_fp_axis": 3,
                            "wavelength_axis": 1,
                            "time_axis": 0,
                        },
                    )
                except ValueError as e:
                    if "name already exists" not in str(e):
                        raise e
                # energy of each PSF, one value per time step and wavelength,
                # as LoadPsf writes it
                norms = psf.sum(axis=(-2, -1))
                try:
                    output_group.write_array("norm", norms)
                except ValueError as e:
                    if "name already exists" in str(e):
                        pass  # Skip if dataset already exists
                    else:
                        raise e

                # Write wavelength if it doesn't exist
                try:
                    output_group.write_quantity(
                        "wavelength",
                        focal_plane.spectral * focal_plane.spectral_units,
                    )
                except ValueError as e:
                    if "name already exists" in str(e):
                        pass  # Skip if dataset already exists
                    else:
                        raise e

        return psf


@jit(nopython=True, cache=True)
def populate(
    i0: np.array,
    j0: np.array,
    psf: np.array,
    focal_plane: np.array,
    source: np.array,
) -> np.array:
    """it populates the focal plane adding the pfs"""
    for k in range(len(i0)):
        # this section is to avoid the psf to be out of the focal plane
        # i and j are the indexes of the psf on the focal plane
        # i_start and j_start are the indexes of the start cropped psf on the psf array
        # i_stop and j_stop are the indexes of the end cropped psf on the psf array

        # set the expected end of the psf
        i1 = i0[k] + psf.shape[2]
        j1 = j0[k] + psf.shape[3]

        # psf starting index
        i_start, j_start = 0, 0
        # check that the expected start is not out of the focal plane
        if i0[k] < 0:
            i_start = -i0[k]
            i0[k] = 0
        if j0[k] < 0:
            j_start = -j0[k]
            j0[k] = 0

        # set the actual end of the psf
        i_stop, j_stop = i_start + psf.shape[2], j_start + psf.shape[3]

        # check that the expected end is not out of the focal plane
        if i1 > focal_plane.shape[1]:
            i_stop = i_start + focal_plane.shape[1] - i0[k]
            i1 = focal_plane.shape[1]
        if j1 > focal_plane.shape[2]:
            j_stop = j_start + focal_plane.shape[2] - j0[k]
            j1 = focal_plane.shape[2]

        for i in range(focal_plane.shape[0]):
            psfi = i
            if psf.shape[0] == 1:
                psfi = 0
            focal_plane[i, i0[k] : i1, j0[k] : j1] += (
                psf[psfi, k, i_start:i_stop, j_start:j_stop] * source[i, 0, k]
            )
    return focal_plane

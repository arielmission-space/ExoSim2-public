from copy import deepcopy

import numpy as np
from numba import jit
from scipy.signal import convolve

import exosim.tasks.instrument as instrument
from exosim.tasks.instrument import CreateIntrapixelResponseFunction
from exosim.tasks.task import Task
from exosim.utils.focal_plane_locations import locate_wavelength_windows
from exosim.utils.iterators import iterate_over_chunks
from exosim.utils.types import ArrayType


class ApplyAstronomicalSignal(Task):
    """
    This task applies the astronomical signal to the sub-exposures.
    To do so, it first convolve the astronomical signal with the instrument line shape (ILS)
    on the focal plane. This is done by populating the focal plane with the ILS and then weighting the contributions to each pixel.
    The resulting model is then convolved with the intrapixel response function (IPRF) and downsampled to the sub-exposure time resolution.
    Then is finally multiplied to the sub-exposure signal.

    Returns
    --------
    :class:`~exosim.models.signal.Counts`
        sub-exposure cached signal class

    """

    def __init__(self) -> None:
        """
        Parameters
        ------------
        source: dict
            source parameters
        model: :class:`np.ndarray`
            model of the astronomical signal in a 2D array (wavelength, time)
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal class
        focal_plane: :class:`~exosim.models.signal.CountsPerSecond`
            channel focal plane
        ils: :class:`np.ndarray`
            instrument line shape. The shape is (time, wavelength, spectral direction)
        timeline : :class:`astropy.units.Quantity`
            timeline to compute the signal
        ch_parameters : dict
            channel parameters
        pointing: (:class:`astropy.units.Quantity`, :class:`astropy.units.Quantity`) (optional)
            telescope pointing direction, expressed ad a tuple of RA and DEC in degrees. Default is ``None``
        source_flux: :class:`~astropy.units.Quantity` (optional)
            source flux on the detector in :math:`ct/s`. Default is ``None``.
        """

        self.add_task_param("source", "source")
        self.add_task_param("model", "astronomical signal model")
        self.add_task_param("subexposures", "subexposures")
        self.add_task_param("focal_plane", "focal_plane")
        self.add_task_param("ils", "instrument line shape")
        self.add_task_param("timeline", "timeline")
        self.add_task_param("ch_parameters", "channel parameters")
        self.add_task_param("pointing", "telescope pointing", None)
        self.add_task_param("source_flux", "source_flux", None)

    def execute(self):
        source = self.get_task_param("source")
        source_flux = self.get_task_param("source_flux")
        model = self.get_task_param("model")
        subexposures = self.get_task_param("subexposures")
        focal_plane = self.get_task_param("focal_plane")
        ils = self.get_task_param("ils")
        timeline = self.get_task_param("timeline")
        ch_parameters = self.get_task_param("ch_parameters")
        pointing = self.get_task_param("pointing")

        integration_times = subexposures.metadata["integration_times"]
        # estimate Subexposure midtimes
        se_time = subexposures.time * subexposures.time_units + integration_times / 2
        self.debug(f"se mid-times: {se_time}")

        # check if astro timeline is empty
        if timeline.size == 0:
            self.set_output(subexposures)
            self.debug("timeline is empty")
            return
        # extract the timeline starting point from the model
        timeline = timeline.to(se_time.unit)
        start_t = (np.abs(se_time - timeline[0])).argmin()
        end_t = (np.abs(se_time - timeline[-1])).argmin()

        self.debug(f"model start: {start_t}. model end: {end_t}")
        # one model column per sub-exposure, from start_t to end_t included
        if model.shape[1] != end_t - start_t + 1:
            raise ValueError(
                f"the signal model has {model.shape[1]} time steps, but its "
                f"timeline spans sub-exposures {start_t} to {end_t}"
            )

        # preparing the intrapixel response function
        iprf = self._bild_intrapixel(ch_parameters)
        iprf /= iprf.sum()
        # the kernel may extend over neighbouring pixels (diffusion tails):
        # the decimation step is the oversampling factor, not the kernel size
        osf = int(ch_parameters["detector"].get("oversampling", 1))

        # locate the instrument line shape on the focal plane relative to the source
        _, j0 = locate_wavelength_windows(ils, focal_plane, ch_parameters)
        compute_offset = instrument.ComputeSourcesPointingOffset()
        offset_spectral, _ = compute_offset(
            source=source,
            pointing=pointing,
            parameters=ch_parameters,
        )
        j0 += offset_spectral

        # temporal index of the time dependent ILS
        index = subexposures.metadata["focal_plane_time_indexes"]
        id_start = 0  # index for chunking the model
        for chunk in iterate_over_chunks(
            subexposures.dataset, desc="applying astronomical signal"
        ):
            chunk = list(chunk)  # workaround to replace the tuple first value
            chunk[0] = self.select_chunk_range(chunk[0], start_t, end_t)
            if chunk[0] is not None:
                chunk = tuple(chunk)
                id_stop = id_start + chunk[0].stop - chunk[0].start

                multiplicative_signal, norm = populate(
                    deepcopy(j0),
                    ils,
                    index[chunk[0].start : chunk[0].stop],
                    focal_plane.data.shape[2],
                    model[:, id_start:id_stop],
                    (
                        source_flux / np.sum(source_flux)
                        if source_flux is not None
                        else np.ones(model.shape[0])
                    ),
                )

                # normalise ILS and remove zeroes
                with np.errstate(divide="ignore", invalid="ignore"):
                    multiplicative_signal = np.divide(
                        multiplicative_signal,
                        norm,
                        out=np.ones_like(multiplicative_signal),
                        where=norm != 0,
                    )

                # convolve the model with the intrapixel response function
                multiplicative_signal = convolve_intrapixel(multiplicative_signal, iprf)
                # downsample the model to the subexposure time resolution
                multiplicative_signal = multiplicative_signal[:, osf // 2 :: osf]

                # multiply the model with the subexposure
                subexposures.dataset[chunk] *= multiplicative_signal[:, np.newaxis, :]

                id_start = id_stop

        subexposures.output.flush()
        self.set_output(subexposures)

    def select_chunk_range(
        self, chunk: slice, start_t: int, end_t: int
    ) -> slice | None:
        """
        The frames of a chunk that receive the signal model.

        The model has one column per sub-exposure from ``start_t`` to ``end_t``,
        both included: ``end_t`` is the sub-exposure of the last model time.
        The chunk is cut to those frames. Over all the chunks of a timeline,
        each model frame is then selected exactly once, so the columns of the
        model are consumed in order whatever the chunk size.

        Parameters
        ----------
        chunk : slice
            frames of the chunk, with ``stop`` excluded
        start_t : int
            first sub-exposure of the model
        end_t : int
            last sub-exposure of the model, included

        Returns
        -------
        slice or None
            the frames of the chunk inside the model, or ``None`` if there are
            none

        Examples
        --------
        >>> task = ApplyAstronomicalSignal()
        >>> task.select_chunk_range(slice(5, 15, 1), 7, 13)
        slice(7, 14, 1)
        >>> task.select_chunk_range(slice(0, 7, 1), 7, 13) is None
        True
        """
        first = max(chunk.start, start_t)
        stop = min(chunk.stop, end_t + 1)
        if first >= stop:
            return None
        return slice(first, stop, chunk.step)

    def _bild_intrapixel(self, ch_parameters: dict) -> ArrayType:
        createIntrapixelResponseFunction = CreateIntrapixelResponseFunction()
        iprf, _ = createIntrapixelResponseFunction(parameters=ch_parameters)
        iprf = np.array(iprf)
        # central slice
        # TODO what if the iprf is not odd?
        # TODO what if the wl solution is curved?
        return iprf[iprf.shape[0] // 2, :]


# Without parallel=True: there is no prange here, so numba could only split
# the short slice operations of the inner loop among threads, and the cost of
# starting them made the function slower as threads were added (about 2 s
# with 1 thread, 25 s with 8 and 79 s with 32 on the ExoSim example).


def convolve_intrapixel(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Convolve each row of a multiplicative signal with the intrapixel response,
    normalised by the part of the kernel that falls on the detector.

    The signal is a ratio (the light curve seen by each oversampled column), so
    a column where nothing changes holds 1. A plain convolution with
    ``mode="same"`` treats the samples beyond the detector edges as zeros, and
    the edge pixels then lose the kernel weight that falls outside: with the
    kernels of the example channels, about 4.5% of the signal in the first and
    last pixel, also out of transit. Dividing by the convolution of a row of
    ones (normalised convolution) gives each output sample the weighted mean of
    the samples that exist. Where the whole kernel lies on the detector that
    weight is the kernel sum, so with a kernel normalised to 1 those samples are
    the plain convolution, bit for bit.

    Parameters
    ----------
    signal : :class:`~numpy.ndarray`
        multiplicative signal, shape (time, oversampled spectral columns);
        not modified
    kernel : :class:`~numpy.ndarray`
        1D intrapixel response along the spectral direction, normalised to 1

    Returns
    -------
    :class:`~numpy.ndarray`
        the convolved signal, same shape as ``signal``

    Examples
    --------
    >>> import numpy as np
    >>> out = convolve_intrapixel(
    ...     np.ones((1, 8)), np.array([0.25, 0.5, 0.25])
    ... )
    >>> bool(np.all(out == 1.0))
    True
    """
    weight = convolve(np.ones(signal.shape[1]), kernel, mode="same")
    out = np.empty_like(signal, dtype=np.float64)
    for t in range(signal.shape[0]):
        out[t] = convolve(signal[t], kernel, mode="same") / weight
    return out


@jit(nopython=True, cache=True)
def populate(
    j0: np.ndarray,
    psf: np.ndarray,
    psf_index: np.ndarray,
    shape_spectral: int,
    model: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Creates the variation of the source signal on the focal plane."""
    n_time = model.shape[1]
    ndrs = len(j0)
    psf_width = psf.shape[2]
    time_invariant_psf = psf.shape[0] == 1 or psf_index.shape[0] <= 1

    out = np.zeros((n_time, shape_spectral), dtype=np.float64)
    norm = np.zeros((n_time, shape_spectral), dtype=np.float64)

    if time_invariant_psf:
        psf_idx = psf_index[0] if (psf_index.shape[0] == 1 and psf.shape[0] > 1) else 0
        norm_1d = np.zeros(shape_spectral, dtype=np.float64)
        for k in range(ndrs):
            j0_k = j0[k]
            j1 = j0_k + psf_width

            j_start = 0
            if j0_k < 0:
                j_start = -j0_k
                j0_k = 0

            if j1 > shape_spectral:
                j1 = shape_spectral

            w_k = weights[k]
            span = j1 - j0_k
            for s in range(span):
                pw = psf[psf_idx, k, j_start + s] * w_k
                col = j0_k + s
                norm_1d[col] += pw
                for t in range(n_time):
                    out[t, col] += pw * model[k, t]

        for t in range(n_time):
            for col in range(shape_spectral):
                norm[t, col] = norm_1d[col]
        return out, norm

    for k in range(ndrs):
        j0_k = j0[k]
        j1 = j0_k + psf_width

        j_start = 0
        if j0_k < 0:
            j_start = -j0_k
            j0_k = 0

        if j1 > shape_spectral:
            j1 = shape_spectral

        w_k = weights[k]
        span = j1 - j0_k
        for t in range(n_time):
            psf_index_t = psf_index[t]
            m_kt = model[k, t]
            for s in range(span):
                pw = psf[psf_index_t, k, j_start + s] * w_k
                col = j0_k + s
                out[t, col] += pw * m_kt
                norm[t, col] += pw

    return out, norm

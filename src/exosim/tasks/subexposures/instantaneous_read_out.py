import astropy.units as u
import numpy as np
from numba import jit, prange
from scipy.interpolate import RectBivariateSpline

from exosim.models.signal import Counts
from exosim.tasks.task import Task
from exosim.utils.iterators import iterate_over_chunks
from exosim.utils.operations import operate_over_axis


@jit(nopython=True, cache=True)
def add_jittered_frames(
    frame: np.ndarray,
    osf: int,
    start: int,
    end: int,
    x_jit: np.ndarray,
    y_jit: np.ndarray,
    out: np.ndarray,
) -> None:
    """
    Adds to each pixel of ``out`` the focal plane seen at each jitter position.

    At the jitter position ``k`` the pixel ``(y, x)`` sees the sub-pixel
    ``(osf * y + osf // 2 + y_jit[k], osf * x + osf // 2 + x_jit[k])`` of the
    focal plane. Positions outside the focal plane wrap around to the opposite
    side, once: the offsets must be smaller than the focal plane.

    The jitter positions are the outer loop, so that each step reads the focal
    plane row by row, which is much faster than collecting all the positions
    of one pixel before moving to the next. Every pixel still gets the same
    additions in the same order, so the result does not depend on this choice.

    Parameters
    ----------
    frame: :class:`~numpy.ndarray`
        2D focal plane (spatial, spectral), oversampled by ``osf``
    osf: int
        number of sub-pixels per pixel side
    start: int
        first jitter position to add
    end: int
        jitter position to stop at, not included
    x_jit: :class:`~numpy.ndarray`
        integer offsets along the spectral direction, in sub-pixels
    y_jit: :class:`~numpy.ndarray`
        integer offsets along the spatial direction, in sub-pixels
    out: :class:`~numpy.ndarray`
        2D array of pixels (spatial, spectral), changed in place

    Examples
    --------
    >>> out = np.zeros((1, 2))
    >>> offsets = np.array([0, 1])
    >>> frame = np.arange(18.0).reshape(3, 6)
    >>> add_jittered_frames(
    ...     frame, 3, 0, 2, offsets, np.zeros(2, int), out
    ... )
    >>> out
    array([[15., 21.]])
    """
    n_rows, n_cols = frame.shape
    centre = int(osf // 2)
    cols = np.empty(out.shape[1], np.int64)

    for idx in range(start, end):
        # sub-pixel column seen by each pixel at this jitter position
        for x in range(out.shape[1]):
            col = x_jit[idx] + centre + x * osf
            if col < 0:
                col += n_cols
            elif col >= n_cols:
                col -= n_cols
            cols[x] = col

        for y in range(out.shape[0]):
            row = y_jit[idx] + centre + y * osf
            if row < 0:
                row += n_rows
            elif row >= n_rows:
                row -= n_rows
            for x in range(out.shape[1]):
                out[y, x] = out[y, x] + frame[row, cols[x]]


@jit(nopython=True, cache=True)
def split_subpixels(frame: np.ndarray, osf: int) -> np.ndarray:
    """
    Rearranges an oversampled frame by position inside the pixel.

    The pixels seen at one jitter position are ``osf`` sub-pixels apart in the
    frame. Here they are next to each other in memory, so adding them up is much
    faster (see :func:`add_jittered_planes`).

    Parameters
    ----------
    frame: :class:`~numpy.ndarray`
        oversampled focal plane, ``(n_rows, n_cols)``, both multiples of ``osf``
    osf: int
        sub-pixels per pixel

    Returns
    -------
    :class:`~numpy.ndarray`
        array ``planes`` of shape ``(osf, osf, n_rows // osf, n_cols // osf)``,
        with ``planes[i, j, y, x] = frame[y * osf + i, x * osf + j]``

    Examples
    --------
    >>> split_subpixels(np.arange(8.0).reshape(2, 4), 2)[0, 1]
    array([[1., 3.]])
    """
    ny, nx = frame.shape[0] // osf, frame.shape[1] // osf
    planes = np.empty((osf, osf, ny, nx), dtype=np.float64)
    for y in range(ny):
        for i in range(osf):
            for x in range(nx):
                for j in range(osf):
                    planes[i, j, y, x] = frame[y * osf + i, x * osf + j]
    return planes


@jit(nopython=True, cache=True)
def add_jittered_planes(
    planes: np.ndarray,
    start: int,
    end: int,
    x_jit: np.ndarray,
    y_jit: np.ndarray,
    out: np.ndarray,
) -> None:
    """
    Same sum as :func:`add_jittered_frames`, on a frame rearranged with
    :func:`split_subpixels`.

    Every pixel gets the same additions in the same order, so the result is the
    same bit for bit. Positions outside the focal plane wrap around to the
    opposite side.

    Parameters
    ----------
    planes: :class:`~numpy.ndarray`
        output of :func:`split_subpixels`
    start: int
        first jitter position to add
    end: int
        jitter position to stop at, not included
    x_jit: :class:`~numpy.ndarray`
        spectral jitter offsets, in sub-pixels (integers)
    y_jit: :class:`~numpy.ndarray`
        spatial jitter offsets, in sub-pixels (integers)
    out: :class:`~numpy.ndarray`
        frame the sum is added to, in place, ``(n_rows // osf, n_cols // osf)``

    Examples
    --------
    >>> out = np.zeros((1, 2))
    >>> planes = split_subpixels(np.arange(18.0).reshape(3, 6), 3)
    >>> add_jittered_planes(
    ...     planes, 0, 2, np.array([0, 1]), np.zeros(2, int), out
    ... )
    >>> out
    array([[15., 21.]])
    """
    osf, _, ny, nx = planes.shape
    centre = osf // 2
    for idx in range(start, end):
        # an offset is a whole number of pixels plus a position in the pixel;
        # the divisions round down, so this holds for negative offsets too
        col = x_jit[idx] + centre
        row = y_jit[idx] + centre
        j, i = col % osf, row % osf
        shift_x = (col // osf) % nx
        shift_y = (row // osf) % ny
        # pixels from here on are read from the opposite side
        wrap = nx - shift_x
        for y in range(ny):
            source = planes[i, j, (y + shift_y) % ny]
            # slices with the same index on both sides, so that the compiler
            # can add several pixels at once
            seen, target = source[shift_x:], out[y, :wrap]
            for x in range(wrap):
                target[x] += seen[x]
            seen, target = source[:shift_x], out[y, wrap:]
            for x in range(shift_x):
                target[x] += seen[x]


class InstantaneousReadOut(Task):
    """
    This task implements the instantaneous read out.
    It loads the readout configuration from a dictionary that is produced by :class:`~exosim.tasks.subexposures.prepare_instantaneous_read_out.PrepareInstantaneousReadOut`.
    Then it creates the sub-exposure datacube, with sub-exposure for each NDRs in the ramp sampling scheme.
    Each of these sub-exposures collects more simulation steps, which have their own jitter offset.
    This Task iterates over the time steps to jitter the focal plane and pile it to the appropriate sub-exposure.
    The jittering is based on the focal plane oversampling factor.
    The contributions to each sub-exposures are averaged and the final product is multiplied by its integration time.

    Returns
    --------
    :class:`~exosim.models.signal.Counts`
        sub-exposure cached signal class
    """

    def __init__(self):
        """
        Parameters
        ----------
        readout_parameters: dict
            readout_parameters dict
        focal_plane: :class:`~exosim.models.signal.CountsPerSecond`
            channel focal plane
        pointing_jitter: (:class:`~astropy.units.Quantity`, :class:`~astropy.units.Quantity`,  :class:`~astropy.units.Quantity`)
            Tuple containing the pointing jitter in the spatial and spectral direction expressed in units of deg, and jitter time expressed as sec.
        parameters: dict
            dictionary containing the channel parameters.
            This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        output: str or :class:`~exosim.output.hdf5.hdf5.HDF5Output` or :class:`~exosim.output.hdf5.hdf5.HDF5OutputGroup`
            output file
        dataset_name: str (optional)
            dataset name. Default is "SubExposures".
        """
        self.add_task_param("parameters", "channel parameters dict")
        self.add_task_param("readout_parameters", "channel parameters dict")
        self.add_task_param("focal_plane", "loaded focal plane")
        self.add_task_param("pointing_jitter", "")
        self.add_task_param("output_file", "output file")
        self.add_task_param("dataset_name", "dataset name", "SubExposures")
        self.add_task_param(
            "slicing",
            "jittering by slice, avoid to create a large cube in memory",
            False,
        )
        self.store_dict = {}

    def execute(self):
        parameters = self.get_task_param("parameters")
        readout_parameters = self.get_task_param("readout_parameters")
        pointing_jitter = self.get_task_param("pointing_jitter")
        focal_plane = self.get_task_param("focal_plane")
        output_file = self.get_task_param("output_file")
        dataset_name = self.get_task_param("dataset_name")

        focal = focal_plane.data.astype(np.float64)
        base_osf = focal_plane.metadata["oversampling"]

        ndr_integration_times = readout_parameters["ndr_integration_times"]
        clock = readout_parameters["simulation_clock"]
        fp_time = readout_parameters["fp_time"]
        start_index = readout_parameters["ndr_start_cumulative_sequence"].astype(int)
        end_index = readout_parameters["ndr_end_cumulative_sequence"].astype(int)
        saveMemory = self.get_task_param("slicing")
        out = Counts(
            spectral=focal_plane.spectral[int(base_osf // 2) :: base_osf]
            * focal_plane.spectral_units,
            time=(start_index * clock).to(u.hr),
            data=None,
            spatial=focal_plane.spatial[int(base_osf // 2) :: base_osf]
            * focal_plane.spatial_units,
            shape=(
                end_index.shape[0],
                focal.shape[1] // base_osf,
                focal.shape[2] // base_osf,
            ),
            cached=True,
            output=output_file,
            dataset_name=dataset_name,
            output_path=None,
            metadata={"integration_times": ndr_integration_times},
            dtype=np.float64,
        )
        out.metadata["focal_plane_time_indexes"] = fp_time

        if pointing_jitter != (None, None, None):
            self.debug("Pointing jitter found")

            # if jitter is enabled, the following key are available
            mag = readout_parameters["mag"]
            osf = base_osf * mag
            y_jit = (readout_parameters["y_jit"] * osf / u.pix).value
            x_jit = (readout_parameters["x_jit"] * osf / u.pix).value

            # round to the nearest sub-pixel (ties up, also for negative
            # values): int() truncates toward zero and shrinks the amplitude
            y_jit = self.round_to_subpixel(y_jit)
            x_jit = self.round_to_subpixel(x_jit)

            force_conservation = bool(parameters.get("force_power_conservation"))

            if saveMemory:
                """
                debug=False
                if debug:
                    new_focal = [self.oversample(fp, mag, base_osf) for fp in focal]
                """

                if mag != 1:
                    _xin, _yin, xout, yout = self.get_oversample_factors(
                        focal[0, ...], mag, base_osf
                    )

                    yshape = int(yout.shape[0] // osf)
                    xshape = int(xout.shape[0] // osf)

                    # time_line = np.zeros((start_index.shape[0], int(yout.shape[0]  // osf),
                    # int( xout.shape[0]// osf)),dtype=np.float64,)

                else:
                    yshape = int(focal.shape[1] // osf)
                    xshape = int(focal.shape[2] // osf)

                self.info(
                    "jittering {} for {}".format(dataset_name, parameters["value"])
                )

                for chunk in iterate_over_chunks(
                    out.dataset,
                    desc="jittering {}".format(parameters["value"]),
                ):
                    time_line = np.zeros(
                        (start_index[chunk[0]].shape[0], yshape, xshape),
                        dtype=np.float64,
                    )
                    # one jittered frame per sub-exposure of the chunk, at the
                    # pixel resolution (the focal plane is oversampled)
                    t_cache = -1
                    fp_cache = None
                    time_line_slice = None

                    for ndr in range(start_index[chunk[0]].shape[0]):
                        # select the focal plane at the right time
                        t = fp_time[chunk[0]][ndr]

                        fp_slice = focal[t, ...]

                        if t == t_cache:
                            fp = fp_cache
                        else:
                            if mag != 1:
                                fp = self.oversample(fp_slice, mag, base_osf)
                            else:
                                fp = fp_slice
                            t_cache = t
                            fp_cache = fp
                        time_line_slice = self.jittering_the_focalplane_by_slice(
                            fp,
                            osf,
                            start_index[chunk[0]],
                            end_index[chunk[0]],
                            x_jit,  # whole timeline: the indexes above are absolute positions on it
                            y_jit,
                            fp_time[chunk[0]],
                            time_line[ndr, ...],
                            ndr,
                        )
                        time_line[ndr, ...] = time_line_slice

                    if not force_conservation:
                        time_line = operate_over_axis(
                            time_line, ndr_integration_times[chunk[0]].value, 0, "*"
                        )
                    out.dataset[chunk] = time_line

                out.output.flush()
            else:
                # apply jitter magnification
                if mag != 1:
                    self.info(f"resampling the focal plane: magnification factor {mag}")

                    # resampling the focal plane and replace it with a new array
                    new_focal = [self.oversample(fp, mag, base_osf) for fp in focal]
                    focal = np.array(new_focal)

                    self.debug(f"focal plane resampled: new shape {focal.shape}")
                self.info(
                    "jittering {} for {}".format(dataset_name, parameters["value"])
                )

                for chunk in iterate_over_chunks(
                    out.dataset,
                    desc="jittering {}".format(parameters["value"]),
                ):
                    dset = self.jittering_the_focalplane(
                        focal,
                        osf,
                        start_index[chunk[0]],
                        end_index[chunk[0]],
                        x_jit,  # whole timeline: the indexes above are absolute positions on it
                        y_jit,
                        fp_time[chunk[0]],
                    )
                    if not force_conservation:
                        dset = operate_over_axis(
                            dset, ndr_integration_times[chunk[0]].value, 0, "*"
                        )
                    out.dataset[chunk] = dset

                out.output.flush()

            # When power conservation is requested, apply it on the averaged
            # jittered frames before multiplying by the integration times.
            if force_conservation:
                self.warning("forcing power conservation")
                self.force_power_conservation(
                    out, parameters, focal_plane, fp_time, base_osf
                )

                # applying integration time to the jittered focal planes
                for chunk in iterate_over_chunks(
                    out.dataset,
                    desc="applying integration time {}".format(parameters["value"]),
                ):
                    dset = out.dataset[chunk]
                    dset = operate_over_axis(
                        dset, ndr_integration_times[chunk[0]].value, 0, "*"
                    )

                    out.dataset[chunk] = dset

                out.output.flush()

        else:
            self.info(
                "no jitter in {} for {}".format(dataset_name, parameters["value"])
            )
            focal = np.array(
                focal_plane.data[
                    :, int(base_osf // 2) :: base_osf, int(base_osf // 2) :: base_osf
                ]
            )
            for chunk in out.dataset.iter_chunks():
                dset = self.replicating_the_focalplane(
                    focal, start_index[chunk[0]], fp_time[chunk[0]]
                )
                self.debug("focal plane replicated")

                dset = operate_over_axis(
                    dset, ndr_integration_times[chunk[0]].value, 0, "*"
                )

                out.dataset[chunk] = dset

            out.output.flush()

        self.set_output(out)

    def force_power_conservation(self, out, parameters, focal_plane, fp_time, base_osf):
        # ``focal_plane`` is the original (not magnified) focal plane, sampled
        # with the oversampling factor ``base_osf``: the power of one pixel
        # is the sum of its ``base_osf**2`` sub-pixels divided by ``base_osf**2``.
        # The jitter magnification does not enter here.

        total_power = np.empty(out.dataset.shape[0])
        desired_power = np.empty(out.dataset.shape[0])

        for chunk in iterate_over_chunks(
            out.dataset,
            desc="computing median incoming power {}".format(parameters["value"]),
        ):
            # computing the total power in the jittered focal plane
            dset = out.dataset[chunk]
            total_power[chunk[0]] = dset.sum(axis=-1).sum(axis=-1)

            # computing the desired power from the original focal planes
            fp_time_ = fp_time[chunk[0]]
            fp_times = list(set(fp_time_))
            for time_id in fp_times:
                mask = np.where(fp_time_ == time_id)[0]
                # I estimated the expected power from the oversampled focal plane
                desired_power[chunk[0]][mask] = (
                    np.sum(focal_plane.data[time_id]) / base_osf**2
                )

        # applying integration time to the jittered focal planes
        for chunk in iterate_over_chunks(
            out.dataset,
            desc="forcing conservation of power {}".format(parameters["value"]),
        ):
            dset = out.dataset[chunk]
            dset = operate_over_axis(
                dset, desired_power[chunk[0]] / total_power[chunk[0]], 0, "*"
            )

            out.dataset[chunk] = dset

        out.output.flush()

        self.store_dict.update(
            {"median_power": desired_power, "total_power": total_power}
        )

    @staticmethod
    def round_to_subpixel(jitter: np.ndarray) -> np.ndarray:
        """
        Converts a jitter offset, in units of sub-pixels, to the nearest
        integer sub-pixel (``floor(x + 0.5)``: ties go up, for negative values
        too). Truncating toward zero instead would shrink the jitter amplitude.

        Parameters
        ----------
        jitter: :class:`~numpy.ndarray`
            offsets in sub-pixels

        Returns
        -------
        :class:`~numpy.ndarray`
            integer offsets
        """
        return np.floor(np.asarray(jitter, dtype=np.float64) + 0.5).astype(int)

    @staticmethod
    def get_oversample_factors(fp, ad_osf, osf):
        """
        Used in oversample method to determine the shape of the arrays.

        The focal plane has a base oversampling factor ``osf`` and is
        magnified by ``ad_osf``, so that the readout oversampling factor is
        ``o = osf * ad_osf``. The centre of the physical pixel ``m`` is the
        sub-pixel ``osf * m + osf // 2`` of the input and the sub-pixel
        ``o * m + o // 2`` of the output. The output grid is built so that
        these two sub-pixels coincide on the sky: the new sub-pixel ``n``
        samples the input at the coordinate
        ``osf // 2 + (n - o // 2) / ad_osf``, in units of input sub-pixels.
        Therefore the pixel centres do not move whatever the parity of
        ``osf`` and ``ad_osf``.

        Parameters
        ----------
        fp: :class:`~numpy.ndarray`
            2D focal plane
        ad_osf: int
            magnification factor
        osf: int
            base oversampling factor of ``fp``

        Returns
        -------
        :class:`~numpy.ndarray`
            the x and y grids used in the input and output of the oversampling

        """
        xin = np.linspace(0, fp.shape[1] - 1, fp.shape[1])
        yin = np.linspace(0, fp.shape[0] - 1, fp.shape[0])

        # the output grid has ad_osf points per input sub-pixel; the new
        # sub-pixel o // 2 sits on the input sub-pixel osf // 2
        centre = (int(osf) * int(ad_osf)) // 2
        xout = int(osf) // 2 + (np.arange(fp.shape[1] * ad_osf) - centre) / ad_osf
        yout = int(osf) // 2 + (np.arange(fp.shape[0] * ad_osf) - centre) / ad_osf
        return xin, yin, xout, yout

    @staticmethod
    def oversample(fp: np.array, ad_osf: int, osf: int) -> np.array:
        """
        It increases the oversampling factor of the focal plane.
        The centres of the physical pixels are preserved: the sub-pixel
        ``osf * m + osf // 2`` of the input and the sub-pixel
        ``o * m + o // 2`` of the output, with ``o = osf * ad_osf``, are the
        same position (see :meth:`get_oversample_factors`).

        Parameters
        ----------
        fp: :class:`~numpy.ndarray`
            2D focal plane
        ad_osf: int
            magnification factor
        osf: int
            base oversampling factor of ``fp``

        Returns
        -------
        :class:`~numpy.ndarray`
            2D focal plane sampled with the new oversampling factor
        """
        xin, yin, xout, yout = InstantaneousReadOut.get_oversample_factors(
            fp, ad_osf, osf
        )

        # interpolate fp onto new grid
        fn = RectBivariateSpline(yin, xin, fp)
        return fn(yout, xout)

    @staticmethod
    @jit(nopython=True, parallel=True, cache=True)
    def jittering_the_focalplane_by_slice(
        fp: np.array,
        osf: int,
        start_index: np.array,
        end_index: np.array,
        x_jit: np.array,
        y_jit: np.array,
        _fp_time: np.array,
        time_line_slice: np.array,
        ndr: int,
    ) -> np.array:
        """
        Same as jittering_the_focalplane but to operate only on a single slice fp
        """
        add_jittered_frames(
            fp, osf, start_index[ndr], end_index[ndr], x_jit, y_jit, time_line_slice
        )
        # divide by the number of jitter positions added
        return time_line_slice / (end_index[ndr] - start_index[ndr])

    @staticmethod
    @jit(nopython=True, parallel=True, cache=True)
    def jittering_the_focalplane(
        fp: np.array,
        osf: int,
        start_index: np.array,
        end_index: np.array,
        x_jit: np.array,
        y_jit: np.array,
        _fp_time: np.array,
    ) -> np.array:
        # create an empty array to store the jittered focal plane
        time_line = np.zeros(
            (
                start_index.shape[0],
                int(fp.shape[1] // osf),
                int(fp.shape[2] // osf),
            ),
            dtype=np.float64,
        )
        n_ndr = start_index.shape[0]
        # the wrap-around keeps the position in the pixel only if the plane has
        # a whole number of pixels
        whole = fp.shape[1] % osf == 0 and fp.shape[2] % osf == 0
        if n_ndr > 0 and whole:
            # rearrange once each focal plane used here: indexes of the focal
            # planes in use, and position of each sub-exposure's plane among them
            times = np.unique(_fp_time[:n_ndr])
            which = np.searchsorted(times, _fp_time[:n_ndr])
            planes = np.empty(
                (times.shape[0], osf, osf, time_line.shape[1], time_line.shape[2]),
                dtype=np.float64,
            )
            for k in prange(times.shape[0]):
                planes[k] = split_subpixels(fp[times[k]], osf)
            for ndr in prange(n_ndr):
                start, end = start_index[ndr], end_index[ndr]
                add_jittered_planes(
                    planes[which[ndr]], start, end, x_jit, y_jit, time_line[ndr]
                )
                # divide by the number of jitter positions added
                time_line[ndr] = time_line[ndr] / (end - start)
            return time_line

        # iterate over the timeline sub-exposures
        for ndr in prange(start_index.shape[0]):
            # select the focal plane at the right time
            t = _fp_time[ndr]
            add_jittered_frames(
                fp[t],
                osf,
                start_index[ndr],
                end_index[ndr],
                x_jit,
                y_jit,
                time_line[ndr],
            )
            # divide by the number of jitter positions added
            time_line[ndr] = time_line[ndr] / (end_index[ndr] - start_index[ndr])
        return time_line

    @staticmethod
    @jit(nopython=True, parallel=True, cache=True)
    def replicating_the_focalplane(
        fp: np.ndarray, index: np.ndarray, fp_time: np.ndarray
    ) -> np.ndarray:
        fp = fp.astype(np.float64)
        index = index.astype(np.int64)
        fp_time = fp_time.astype(np.int64)

        n_nDR, n_y, n_x = index.shape[0], fp.shape[1], fp.shape[2]
        time_line = np.empty((n_nDR, n_y, n_x), dtype=np.float64)

        for ndr in prange(n_nDR):
            t = fp_time[ndr]
            time_line[ndr] = fp[t]

        return time_line

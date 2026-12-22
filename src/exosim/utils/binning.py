import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import binned_statistic

from exosim.log import with_logger


@with_logger
def rebin(
    x,
    xp,
    fp,
    axis=0,
    mode="mean",
    fill_value=0.0,
    logger=None,
):
    """
    This function can resample multidimensional array along a given axis.
    Resample a function fp(xp) over the new grid x, rebinning if necessary,
    otherwise interpolates. Interpolation is done using 'linear' method.
    The two paths treat unsampled coordinates differently.
    When interpolating, coordinates outside the data are filled with
    ``fill_value`` (a number, or ``"extrapolate"`` for linear extrapolation).
    When binning, ``fill_value`` is not used: every output point whose bin
    contains no sample, in particular points beyond the data, is NaN.
    Callers that need finite values must fill those NaN themselves.

    NaN in the inputs are left out. In a multidimensional ``fp`` this is done
    for each slice along ``axis`` on its own, so a slice gives the same result
    as it does alone, whatever the others hold. A slice with fewer than two
    samples left is NaN.

    Parameters
    ----------
    x: 	:class:`~numpy.ndarray`
        New coordinates
    fp:	:class:`~numpy.ndarray`
        y-coordinates to be resampled
    xp:	:class:`~numpy.ndarray`
        x-coordinates at which fp are sampled
    axis: int (optional)
        fp axis to resample. Default is 0.
    mode: str (optional)
        the mode indicates the statistic to use for binning by :func:`scipy.stats.binned_statistic`.
        Default is 'mean'.
    fill_value: float or str (optional)
        fill value for unsampled coordinates, used by the interpolation path
        only (see above). Default is 0.0.


    Returns
    -------
    :class:`~numpy.ndarray`
        re-sampled fp

    Raises
    -------
    NotImplementedError
        If the mode is not implemented.
    ValueError
        If ``x`` or ``xp`` have fewer than two different values.

    Examples
    ---------
    >>> import numpy as np
    >>> from exosim.utils.binning import rebin

    We define the original function, sampled in data 50 points:

    >>> xp = np.linspace(1, 10, 50)
    >>> fp = np.sin(xp)

    We bin it down, sampling it at 10 points

    >>> x_bin = np.linspace(1, 10, 10)
    >>> f_bin = rebin(x_bin, xp, fp)

    We wl_interpolate the original function, sampling it at 100 points

    >>> x_inter = np.linspace(1, 10, 100)
    >>> f_inter = rebin(x_inter, xp, fp)


    To compare the outcome of our interpolation, we produce a plot.

    >>> import matplotlib.pyplot as plt
    >>> fig, (ax0, ax1) = plt.subplots(2, 1)

    In the top panel we want to see the original function compared to the binned one and the interpolated one.

    >>> ax0.plot(xp, fp, label="original array", alpha=0.5, c="r")
    >>> ax0.scatter(
    ...     x_inter,
    ...     f_inter,
    ...     marker="X",
    ...     label="interpolated array",
    ...     alpha=0.5,
    ... )
    >>> ax0.scatter(
    ...     x_bin,
    ...     f_bin,
    ...     marker="V",
    ...     label="binned array",
    ...     alpha=0.5,
    ... )
    >>> ax0.legend()

    In the bottom panel we compare each function with the true value and we divide this quantity by the true value.

    >>> ax1.axhline(0, c="r", alpha=0.5)
    >>> ax1.scatter(
    ...     x_inter,
    ...     (f_inter - np.sin(x_inter)) / np.sin(x_inter),
    ...     marker="X",
    ...     label="interpolated array",
    ...     alpha=0.5,
    ... )
    >>> ax1.scatter(
    ...     x_bin,
    ...     (f_bin - np.sin(x_bin)) / np.sin(x_bin),
    ...     marker="v",
    ...     label="binned array",
    ...     alpha=0.5,
    ... )
    >>> ax1.legend()
    >>> plt.show()

    .. plot:: mpl_examples/rebin.py

    It's important to notice here that when we perform the binning, we are not simply resampling the input function,
    but we are using the mean value inside each of the bins.
    """

    fp = np.array(fp)
    if fp.ndim > 1 and np.isnan(fp).any():
        return _rebin_with_gaps(
            x, xp, fp, axis, mode=mode, fill_value=fill_value, logger=logger
        )
    x, xp, fp = _clean_up_inputs(x, xp, fp, axis, logger=logger)

    # binning
    idx = np.where(
        np.logical_and(x > np.min(xp), x < np.max(xp))
    )  # I'm only investigating in the interested area of the grid
    try:
        if (
            np.diff(xp).max() < np.diff(x[idx]).min()
        ):  # using max vs min I'm sure that if there is an empty bin it switches to interpolate
            return _bin_with_statistics(x, xp, fp, axis, statistic=mode, logger=logger)
        return _interpolating(x, xp, fp, axis, fill_value=fill_value, logger=logger)
    except ValueError:
        # if there are empty bins, switch to interpolation
        logger.warning("empty bins, switching to interpolation")
        return _interpolating(x, xp, fp, axis, fill_value=fill_value, logger=logger)


def _rebin_with_gaps(x, xp, fp, axis, mode, fill_value, logger):
    """
    Resamples a multidimensional ``fp`` that contains NaN.

    The slices along ``axis`` can miss different samples, so there is no single
    ``xp`` for all of them. The slices that miss the same samples are resampled
    together by :func:`rebin`, without those samples.

    Parameters
    ----------
    x, xp, fp, axis, mode, fill_value, logger:
        as in :func:`rebin`; ``fp`` has at least two dimensions

    Returns
    -------
    :class:`~numpy.ndarray`
        re-sampled fp. A slice with fewer than two samples left is NaN.

    Examples
    --------
    The second row misses the sample at 1, and the first one is not affected:

    >>> fp = np.array([[0.0, 1.0, 2.0], [0.0, np.nan, 2.0]])
    >>> rebin(np.array([0.5, 1.0, 1.5]), np.arange(3.0), fp, axis=1)
    array([[0.5, 1. , 1.5],
           [0.5, 1. , 1.5]])
    """
    x, xp = _drop_duplicates(_drop_nan(x)), np.array(xp)
    moved = np.moveaxis(fp, axis, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    present = ~np.isnan(rows) & ~np.isnan(xp)
    out = np.full((rows.shape[0], x.size), np.nan)
    patterns, which = np.unique(present, axis=0, return_inverse=True)
    for i, keep in enumerate(patterns):
        if np.unique(xp[keep]).size < 2:
            continue
        same = which.ravel() == i
        out[same] = rebin(
            x,
            xp[keep],
            rows[same][:, keep],
            axis=1,
            mode=mode,
            fill_value=fill_value,
            logger=logger,
        )
    return np.moveaxis(out.reshape(*moved.shape[:-1], x.size), -1, axis)


def bin_edges(x):
    """
    Edges of the bins centred on the points ``x``.

    Inner edges are the midpoints between neighbouring points. The outer
    edges sit half a spacing beyond the end points, so the first and last
    bins are as wide as their neighbours and centred on their points.

    Parameters
    ----------
    x: :class:`~numpy.ndarray`
        bin centres, sorted, at least two points

    Returns
    -------
    :class:`~numpy.ndarray`
        ``x.size + 1`` bin edges
    """
    x = np.asarray(x, dtype=float)
    mid = 0.5 * (x[1:] + x[:-1])
    x0 = x[0] - (mid[0] - x[0])
    x1 = x[-1] + (x[-1] - mid[-1])
    return np.concatenate(([x0], mid, [x1]))


def _bin_with_statistics(x, xp, fp, axis, statistic="mean", logger=None):
    logger.debug("binning")

    bin_x = bin_edges(x)
    fp = np.asarray(fp)
    if fp.ndim == 1:
        return binned_statistic(xp, fp, bins=bin_x, statistic=statistic)[0]
    # Bin all slices along `axis` in one call so `xp` is digitised only once.
    moved = np.moveaxis(fp, axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    binned = binned_statistic(xp, flat, bins=bin_x, statistic=statistic)[0]
    return np.moveaxis(binned.reshape(*moved.shape[:-1], binned.shape[-1]), -1, axis)


def _interpolating(x, xp, fp, axis, fill_value=0.0, logger=None):
    logger.debug("interpolating")

    func = interp1d(
        xp,
        fp,
        axis=axis,
        fill_value=fill_value,
        assume_sorted=False,
        bounds_error=False,
        kind="linear",
    )
    return func(x)


def _drop_nan(x):
    """Returns the array ``x`` without its NaN."""
    x = np.array(x)
    return x[~np.isnan(x)]


def _last_of_each_run(x):
    """
    Mask that keeps the last point of each run of equal values in ``x``.

    An ``x`` that is not sorted is kept whole. Fewer than two different points
    are a ``ValueError``: they define neither a bin nor an interval.
    """
    step = np.diff(x)
    if not step.any():
        raise ValueError("rebin needs at least two different coordinates")
    if step.min() != 0:
        return np.ones(x.size, dtype=bool)
    return np.append(step != 0, True)


def _drop_duplicates(x):
    """Returns the sorted array ``x`` with each value once."""
    return x[_last_of_each_run(x)]


def _clean_up_inputs(x, xp, fp, axis, logger=None):
    """
    Removes the NaN and the repeated coordinates from the inputs of ``rebin``.

    NaN in ``fp`` are removed only from a one-dimensional array: with more
    dimensions they are dealt with in :func:`_rebin_with_gaps`.

    Returns
    -------
    tuple
        the new ``x``, ``xp`` and ``fp``
    """
    xp = np.array(xp)
    fp = np.array(fp)

    # remove NaNs
    keep = ~np.isnan(xp)
    if fp.ndim == 1:
        keep &= ~np.isnan(fp)
    if not keep.all():
        logger.debug("Nans found in input arrays: removing them")
        xp, fp = xp[keep], np.compress(keep, fp, axis=axis)
    x = _drop_nan(x)

    # remove duplicates
    keep = _last_of_each_run(xp)
    if not keep.all():
        logger.debug("duplicates found in input x array: removing them")
        xp, fp = xp[keep], np.compress(keep, fp, axis=axis)
    x = _drop_duplicates(x)

    return x, xp, fp

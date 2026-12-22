import numpy as np
from photutils.aperture import EllipticalAperture
from scipy.optimize import brentq, minimize_scalar


def psf_centre(shape):
    """
    Position of the PSF centre in a focal plane, in pixels.

    The focal plane puts the PSF centre on the pixel ``n // 2`` of each axis
    (see :mod:`exosim.utils.focal_plane_locations`). With the :mod:`photutils`
    convention, where pixel :math:`i` covers :math:`i - 0.5` to :math:`i + 0.5`,
    that is the position ``n // 2``. For an even ``n`` it is also ``n / 2``, but
    for an odd ``n`` it is half a pixel before it.

    Parameters
    ----------
    shape: (int, int)
        shape of the array, (spatial, spectral)

    Returns
    -------
    (int, int)
        x (spectral, axis 1) and y (spatial, axis 0) position of the centre, the
        order of :mod:`photutils`

    Examples
    --------
    >>> psf_centre((33, 64))
    (32, 16)
    """
    return shape[1] // 2, shape[0] // 2


def whole_axis(n):
    """
    Centre and size of an aperture side that covers all the pixels of an axis.

    With the :mod:`photutils` convention an axis of ``n`` pixels goes from
    :math:`-0.5` to :math:`n - 0.5`, so its centre is :math:`(n - 1) / 2`.

    Parameters
    ----------
    n: int
        number of pixels along the axis

    Returns
    -------
    float
        centre, in pixels
    int
        size, in pixels: ``n``

    Examples
    --------
    >>> whole_axis(64)
    (31.5, 64)
    """
    return (n - 1) / 2, n


def _rectangle_energy(ima, center, w, h):
    r"""
    Sum of the image inside a rectangle, with exact pixel overlaps.

    Pixel :math:`i` covers the interval from :math:`i - 0.5` to :math:`i + 0.5`, as
    in :mod:`photutils`. The part of a pixel inside a rectangle with sides along the
    axes is the product of its overlaps along x and along y, so the sum is
    :math:`\sum_{ij} o^y_i \, I_{ij} \, o^x_j`. It is computed here because the
    `exact` method of :mod:`photutils` is an approximation for rectangles in some of
    the versions ExoSim supports (seen in 2.3.0, with errors of about 1e-4).

    Parameters
    ----------
    ima: :class:`~numpy.ndarray`
        two-dimensional array
    center: (float, float)
        x (axis 1) and y (axis 0) position of the rectangle centre, in pixels
    w: float
        side along x, in pixels
    h: float
        side along y, in pixels

    Returns
    -------
    float
        sum of the image in the rectangle, in the units of the image. The part of
        the rectangle outside the image adds nothing.

    Examples
    --------
    >>> import numpy as np
    >>> float(_rectangle_energy(np.ones((5, 5)), (2, 2), 2.0, 1.5))
    3.0
    """

    def overlap(n_pixels, middle, side):
        edges = np.arange(n_pixels + 1) - 0.5
        return np.diff(np.clip(edges, middle - side / 2, middle + side / 2))

    rows = overlap(ima.shape[0], center[1], h)
    columns = overlap(ima.shape[1], center[0], w)
    return rows @ ima @ columns


def _ellipse_energy(ima, center, a, b):
    """Sum of the image inside an ellipse of semi-axes a (x) and b (y), in pixels,
    with the exact overlaps of :mod:`photutils`; 0 if it is outside the image."""
    mask = EllipticalAperture(center, a=a, b=b).to_mask(method="exact")
    weighted = mask.multiply(ima)
    return 0.0 if weighted is None else weighted.sum()


def _check_inputs(ima, desired_ene):
    """
    Raises
    ------
    ValueError
        if the energy is not a fraction between 0 and 1 (91% is 0.91), or the
        image has no energy
    """
    if not 0 < desired_ene < 1:
        raise ValueError(
            f"the encircled energy must be between 0 and 1, got {desired_ene}"
        )
    if not ima.sum() > 0:
        raise ValueError("the image has no energy to enclose")


def _smallest_aperture(energy, ima, desired_ene, center):
    """
    Sides of the smallest aperture that holds a fraction of the energy of an image.

    Many apertures hold the same energy, from long and thin to short and wide, so
    the energy alone does not choose one. Here the two sides are written as
    :math:`x = s \\sqrt{r}` and :math:`y = s / \\sqrt{r}`. At a fixed ratio
    :math:`r` the energy grows with :math:`s`, so a single :math:`s` holds the
    energy asked for, and the area is proportional to :math:`s^2`. The ratio with
    the smallest :math:`s` is looked for on a logarithmic grid, up to sides in the
    ratio of twice the array size, and then refined around the best point. The grid
    is there because the pixels make more than one local minimum.

    Parameters
    ----------
    energy: callable
        gives the sum of the image in the aperture, from the image, the centre, the
        side along x and the side along y (semi-axes for an ellipse)
    ima: :class:`~numpy.ndarray`
        two-dimensional array
    desired_ene: float
        fraction of the energy, between 0 and 1
    center: (float, float)
        x (spectral) and y (spatial) position of the aperture centre, in pixels

    Returns
    -------
    (float, float)
        sides along x and along y, in pixels
    float
        fraction of the energy in the aperture

    Raises
    ------
    ValueError
        if the energy is not between 0 and 1, the image is empty or the centre is
        too far from it
    """
    _check_inputs(ima, desired_ene)
    total = ima.sum()
    size = max(ima.shape)
    log_ratio_max = np.log(2.0 * size)

    def sides(log_ratio, scale):
        return scale * np.exp(log_ratio / 2), scale * np.exp(-log_ratio / 2)

    def ene_func(log_ratio, scale):
        x, y = sides(log_ratio, scale)
        return energy(ima, center, x, y) / total

    def scale_func(log_ratio, largest):
        """Scale that holds the energy, infinite if it is larger than `largest`."""
        if ene_func(log_ratio, largest) < desired_ene:
            return np.inf
        return brentq(
            lambda scale: ene_func(log_ratio, scale) - desired_ene,
            1e-6 * largest,
            largest,
            xtol=1e-9,
        )

    # from the compact apertures to the elongated ones, each tried only up to the
    # best scale so far: beyond it the aperture is larger and can't be the answer
    step = log_ratio_max / 30
    log_ratio, scale = 0.0, scale_func(0.0, 4.0 * size)
    if not np.isfinite(scale):
        raise ValueError("the aperture centre is too far from the image")
    for n in range(1, 31):
        for candidate in (-n * step, n * step):
            new_scale = scale_func(candidate, scale)
            if new_scale < scale:
                log_ratio, scale = candidate, new_scale

    # one step away from the best ratio the scale is at most exp(step / 2) times
    # larger, because that aperture contains the best one
    largest = scale * np.exp(step / 2) * 1.001
    res = minimize_scalar(
        lambda ratio: scale_func(ratio, largest),
        bounds=(log_ratio - step, log_ratio + step),
        method="bounded",
        options={"xatol": 1e-4},
    )
    if res.fun < scale:
        log_ratio, scale = res.x, res.fun
    return sides(log_ratio, scale), ene_func(log_ratio, scale)


def find_rectangular_aperture(
    ima, desired_ene, center=None, start_h=None, start_w=None
):
    """
    Estimates the smallest rectangular aperture to collect the desired Encircled Energy from a PSF.
    The energy is computed with exact pixel overlaps.

    Parameters
    ----------
    ima: :class:`~numpy.ndarray`
        two-dimensional array.
    desired_ene: float
        desired Encircled Energy
    center: (float, float)
        spectral and spatial coordinates of the aperture center in pixels.
        If None, the pixel where the focal plane puts the PSF,
        :func:`psf_centre`. Default is `None`
    start_h: int
        not used any more: the search does not depend on a starting point
    start_w: int
        not used any more, as `start_h`

    Returns
    -------
    (float, float)
        sizes of the rectangular aperture (h,w): the height is along the spatial
        direction (array axis 0), the width along the spectral one (axis 1)
    float
        number of pixels in the aperture
    float
        encircled energy collected by the aperture

    Raises
    ------
    ValueError
        if the desired energy is not between 0 and 1, or the image is empty

    Example
    --------
    In this example we find the optimal aperture containing the 85% of the energy of a PSF.

    >>> import matplotlib.pyplot as plt
    >>> import astropy.units as u
    >>> import photutils
    >>> from exosim.utils.aperture import find_rectangular_aperture
    >>> from exosim.utils.psf import create_psf
    >>>
    >>> img = create_psf(1 * u.um, (60, 40), 6 * u.um)
    >>> size, area, ene = find_rectangular_aperture(img, 0.85)
    >>> positions = [(img.shape[1] // 2, img.shape[0] // 2)]
    >>> aperture = photutils.aperture.RectangularAperture(
    ...     positions, w=size[1], h=size[0]
    ... )
    >>>
    >>> plt.imshow(img)
    >>> aperture.plot(
    ...     color="r",
    ...     lw=2,
    ... )
    >>> plt.show()

    .. plot:: mpl_examples/find_rectangular_aperture.py

    """

    if center is None:
        center = psf_centre(ima.shape)

    (w, h), ene = _smallest_aperture(_rectangle_energy, ima, desired_ene, center)
    return (h, w), h * w, ene


def find_elliptical_aperture(ima, desired_ene, center=None):
    """
    Estimates the smallest elliptical aperture to collect the desired Encircled Energy from a PSF.
    It uses the apertures of :mod:`photutils`, with exact pixel overlaps.

    Parameters
    ----------
    ima: :class:`~numpy.ndarray`
        two-dimensional array.
    desired_ene: float
        desired Encircled Energy
    center: (float, float)
        spectral and spatial coordinates of the aperture center in pixels.
        If None, the pixel where the focal plane puts the PSF,
        :func:`psf_centre`. Default is `None`

    Returns
    -------
    (float, float)
        semi-axes (a, b) of the elliptical aperture, in pixels, as used by
        :class:`photutils.aperture.EllipticalAperture`
    float
        area of the aperture in pixels, :math:`\\pi a b`
    float
        encircled energy collected by the aperture

    Raises
    ------
    ValueError
        if the desired energy is not between 0 and 1, or the image is empty

    Example
    --------

    In this example we find the optimal aperture containing the 85% of the energy of a PSF.

    >>> import matplotlib.pyplot as plt
    >>> import astropy.units as u
    >>> import photutils
    >>> from exosim.utils.aperture import find_elliptical_aperture
    >>> from exosim.utils.psf import create_psf
    >>>
    >>> img = create_psf(1 * u.um, (60, 40), 6 * u.um)
    >>> size, area, ene = find_elliptical_aperture(img, 0.85)
    >>> positions = [(img.shape[1] // 2, img.shape[0] // 2)]
    >>> aperture = photutils.aperture.EllipticalAperture(
    ...     positions, size[0], size[1]
    ... )
    >>>
    >>> plt.imshow(img)
    >>> aperture.plot(
    ...     color="r",
    ...     lw=2,
    ... )
    >>> plt.show()

    .. plot:: mpl_examples/find_elliptical_aperture.py


    """
    if center is None:
        center = psf_centre(ima.shape)

    (a, b), ene = _smallest_aperture(_ellipse_energy, ima, desired_ene, center)
    return (a, b), np.pi * a * b, ene


def find_bin_aperture(ima, desired_ene, spatial_with, center=None):
    """
    Estimates the smallest rectangular aperture for spectral bin of already fixed spatial size
    to collect the desired Encircled Energy from a PSF. The energy is a fraction of
    that of the bin, the columns of the array inside its spectral size.

    Parameters
    ----------
    ima: :class:`~numpy.ndarray`
        two-dimensional array.
    desired_ene: float
        desired Encircled Energy
    spatial_with: float
        fixed size of the bin along the spectral direction, in pixels (the
        name is historical: it is the spectral width)
    center: (float, float)
        spectral and spatial coordinates of the aperture center in pixels.
        If None, the pixel where the focal plane puts the PSF,
        :func:`psf_centre`. Default is `None`

    Returns
    -------
    float
        size of the rectangular aperture along the spatial direction
    float
        number of pixels in the aperture
    float
        encircled energy collected by the aperture

    Raises
    ------
    ValueError
        if the desired energy is not between 0 and 1, or the image or the bin is
        empty

    Example
    --------
    >>> import numpy as np
    >>> ima = np.zeros((20, 8))
    >>> ima[6:14, 4] = 1.0
    >>> h, area, ene = find_bin_aperture(
    ...     ima, 0.5, 1.0, center=(4, 9.5)
    ... )
    >>> round(float(h), 6), round(float(ene), 6)
    (4.0, 0.5)
    """
    if center is None:
        center = psf_centre(ima.shape)

    _check_inputs(ima, desired_ene)
    # tall enough to hold the whole column for any centre in the array
    full = 4.0 * max(ima.shape)

    def column_energy(h):
        return _rectangle_energy(ima, center, spatial_with, h)

    total = column_energy(full)
    if not total > 0:
        raise ValueError("the spectral bin has no energy to enclose")

    h = brentq(
        lambda height: column_energy(height) / total - desired_ene,
        1e-6,
        full,
        xtol=1e-9,
    )
    return h, h * spatial_with, column_energy(h) / total

import astropy.units as u

from exosim.tasks.task import Task


class Multiaccum(Task):
    r"""
    It computes the MULTIACCUM gain factors from Rauscher and Fox 2007 (http://iopscience.iop.org/article/10.1086/520887/pdf)
    with the correction from Robberto 2009, also reported in Batalha 2017 (https://doi.org/10.1088/1538-3873/aa65b0).

    The MULTIACCUM equation gives the variance of the counts collected over an
    exposure of :math:`n` groups of :math:`m` frames, one group every
    :math:`t_g` seconds, from a ramp fit:

    .. math::

        \sigma^2 = \frac{12(n-1)}{mn(n+1)} \sigma_{read}^2
            + \frac{6(n^2+1)}{5n(n+1)} (n-1) t_g S
            + \frac{(m^2-1)(n-1)}{mn(n+1)} t_f S

    with :math:`S` the photon rate. The radiometric model works with rates
    over the exposure time :math:`(n-1) t_g`, so the photon term is divided by
    it, and both gains are pure numbers:

    .. math::

        G_{read} = \frac{12(n-1)}{mn(n+1)}, \qquad
        G_{shot} = \frac{6(n^2+1)}{5n(n+1)}
            + \frac{m^2-1}{mn(n+1)} \frac{t_f}{t_g}

    Correlated double sampling (:math:`n = 2`, :math:`m = 1`) gives
    :math:`G_{read} = 2` and :math:`G_{shot} = 1`, the values of ExoRad;
    fewer than two groups are read as CDS. A least-squares slope over many
    single-frame groups gives :math:`G_{shot} \to 6/5`. The frame term is
    the one already in the code, with its coefficient left unchanged; for
    :math:`m = 1` it vanishes.

    Returns
    ---------
    float:
        read noise gain factor
    float:
        shot noise gain factor, dimensionless

    Examples
    --------
    >>> import astropy.units as u
    >>> Multiaccum()(
    ...     parameters={
    ...         "n": 2,
    ...         "m": 1,
    ...         "tf": 0 * u.s,
    ...         "tg": 1 * u.s,
    ...     }
    ... )
    [2.0, 1.0]
    """

    def __init__(self):
        """
        Parameters
        __________
        parameters: dict
            dictionary containing the MULTIACCUM channel parameters. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        """
        self.add_task_param("parameters", "multiaccum parameters dict")

    def execute(self):
        self.debug("computing MULTIACCUM")
        parameters = self.get_task_param("parameters")

        n = parameters["n"]
        m = parameters["m"]
        tf = parameters["tf"]
        tg = parameters["tg"]

        if n < 2:
            n = 2.0  # Force to CDS in nRead < 2

        read_gain = 12.0 * (n - 1.0) / (m * (n**2 + n))
        # Variance of the counts divided by the exposure time (n - 1) t_g:
        # the radiometric model multiplies variances of rates, so the gain
        # must be a pure number (CDS: 1, as in ExoRad).
        frame_ratio = u.Quantity(tf / tg).to_value(u.dimensionless_unscaled)
        shot_gain = float(
            6.0 / 5.0 * (n**2 + 1.0) / (n**2 + n)
            + (m**2 - 1.0) / (m * (n**2 + n)) * frame_ratio
        )

        self.set_output([read_gain, shot_gain])

"""
The figures made for each ExoSim product, in one place.

The command line (``exosim focalplane --plot`` and the others), the
``exosim-plot`` command, :class:`~exosim.recipes.simulate_observation.SimulateObservation`
and the MCP server all draw the same figures for the same product. They call the
functions below, so that a figure added or changed here reaches all of them.
:class:`~exosim.recipes.radiometric_model.RadiometricModel` is not among them: it
draws from the table it is computing, target by target, not from a file.

Each function writes PNG files in ``out_dir``; the plotters create the folder.

Examples
--------
>>> from exosim.plots.products import plot_product
>>> plot_product("ndrs", "ndrs.h5", "plots")  # doctest: +SKIP
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .focal_plane_plotter import FocalPlanePlotter
from .ndrs_plotter import NDRsPlotter
from .radiometric_plotter import RadiometricPlotter
from .sub_exposures_plotter import SubExposuresPlotter

if TYPE_CHECKING:
    from collections.abc import Callable

#: products that :func:`plot_product` knows
PRODUCTS = ("focalplane", "radiometric", "subexposures", "ndrs")


def plot_focal_plane(
    input: str,
    out_dir: str,
    time_step: int = 0,
    scale: str = "linear",
    focal_plane_name: str = "focal_plane.png",
) -> list[str]:
    """
    Focal plane at one time step, and the efficiency of each channel.

    Parameters
    ----------
    input: str
        focal plane file, from ``exosim focalplane``
    out_dir: str
        folder for the figures
    time_step: int
        index of the time step to draw
    scale: str
        ``"linear"`` or ``"dB"``
    focal_plane_name: str
        file name of the focal plane figure; the efficiency figure is always
        ``efficiency.png``

    Returns
    -------
    list of str
        paths of the figures written
    """
    plotter = FocalPlanePlotter(input=input)
    plotter.plot_focal_plane(time_step=time_step, scale=scale)
    names = [os.path.join(out_dir, focal_plane_name)]
    plotter.save_fig(names[-1])
    plotter.plot_efficiency()
    names.append(os.path.join(out_dir, "efficiency.png"))
    plotter.save_fig(names[-1])
    return names


def plot_radiometric(
    input: str,
    out_dir: str,
    table_path: str = "radiometric",
    table_name: str = "radiometric.png",
    apertures: bool = True,
    aperture_error: Callable[[Exception], None] | None = None,
) -> list[str]:
    """
    Signal and noise of the radiometric table, and the photometric apertures.

    Parameters
    ----------
    input: str
        radiometric file, from ``exosim radiometric``
    out_dir: str
        folder for the figures
    table_path: str
        group of the table in the file
    table_name: str
        file name of the table figure
    apertures: bool
        draw also ``apertures.png``, the apertures over the focal planes; this
        needs the focal planes in the same file
    aperture_error: callable, optional
        called with the exception when the apertures cannot be drawn, for
        example because the file holds only the table; without it the
        exception is raised

    Returns
    -------
    list of str
        paths of the figures written
    """
    plotter = RadiometricPlotter(input=input, table_path=table_path)
    plotter.plot_table()
    names = [os.path.join(out_dir, table_name)]
    plotter.save_fig(names[-1])
    if apertures:
        try:
            plotter.plot_apertures()
        except Exception as exc:
            if aperture_error is None:
                raise
            aperture_error(exc)
        else:
            names.append(os.path.join(out_dir, "apertures.png"))
            plotter.save_fig(names[-1])
    return names


def plot_subexposures(input: str, out_dir: str) -> None:
    """
    One figure per channel and sub-exposure, from
    :meth:`~exosim.plots.sub_exposures_plotter.SubExposuresPlotter.plot`.

    Parameters
    ----------
    input: str
        sub-exposures file, from ``exosim subexposures``
    out_dir: str
        folder for the figures
    """
    SubExposuresPlotter(input=input).plot(out_dir)


def plot_ndrs(input: str, out_dir: str) -> None:
    """
    One figure per channel and NDR, from
    :meth:`~exosim.plots.ndrs_plotter.NDRsPlotter.plot`.

    Parameters
    ----------
    input: str
        NDRs file, from ``exosim ndrs``
    out_dir: str
        folder for the figures
    """
    NDRsPlotter(input=input).plot(out_dir)


def plot_product(kind: str, input: str, out_dir: str, **kwargs) -> list[str] | None:
    """
    The figures of one product, chosen by name.

    Parameters
    ----------
    kind: str
        one of :data:`PRODUCTS`
    input: str
        the product file
    out_dir: str
        folder for the figures
    kwargs:
        passed to the function of that product

    Returns
    -------
    list of str or None
        what the function of that product returns

    Raises
    ------
    ValueError
        if ``kind`` is not in :data:`PRODUCTS`
    """
    functions = {
        "focalplane": plot_focal_plane,
        "radiometric": plot_radiometric,
        "subexposures": plot_subexposures,
        "ndrs": plot_ndrs,
    }
    if kind not in functions:
        raise ValueError(f"unknown product {kind!r}: expected one of {PRODUCTS}")
    return functions[kind](input, out_dir, **kwargs)

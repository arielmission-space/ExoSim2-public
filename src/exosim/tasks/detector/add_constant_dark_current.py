import astropy.units as u
import numpy as np

from exosim.models.signal import Signal
from exosim.tasks.task import Task
from exosim.utils.checks import check_units
from exosim.utils.iterators import iterate_over_chunks
from exosim.utils.types import ArrayType


class AddConstantDarkCurrent(Task):
    """
    It adds constant dark current to all the pixel in the array.
    The dark current is loaded from the parameters

    Notes
    -----
    This is a default class with standardised inputs and outputs.
    The user can load this class and overwrite the "model" method
    to implement a custom Task to replace this.
    """

    def __init__(self):
        """
        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        parameters: dict
            channel parameters dictionary
        integration_times: :class:`~astropy.units.Quantity`
            sub-exposures integration times
        outputs: :class:`~exosim.output.output.Output` (optional)
            output file
        """
        super().__init__()

        self.add_task_param("subexposures", "sub-exposures cached signal")
        self.add_task_param("parameters", "channel parameters dictionary")
        self.add_task_param(
            "integration_times",
            "subexposures integration times",
        )
        self.add_task_param("output", "output file", None)

    def execute(self):
        self.info("adding dark current")
        subexposures = self.get_task_param("subexposures")
        parameters = self.get_task_param("parameters")
        integration_times = self.get_task_param("integration_times")
        output = self.get_task_param("output")

        self.model(subexposures, parameters, integration_times, output)

    def model(
        self,
        subexposures: Signal,
        parameters: dict,
        integration_times: ArrayType,
        output=None,
    ) -> None:
        """
        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        parameters: dict
            channel parameters dictionary
        integration_times: :class:`~astropy.units.Quantity`
            sub-exposures integration times
        outputs: :class:`~exosim.output.output.Output` (optional)
            output file
        """
        rate = np.asarray(
            self.dark_current(parameters, subexposures).to(u.ct / u.s).value
        )

        for chunk in iterate_over_chunks(
            subexposures.dataset, desc="adding dark current"
        ):
            # counts of each sub-exposure: one value, or one map, per time step
            dc_map = np.multiply.outer(integration_times[chunk[0]].to(u.s).value, rate)
            data = subexposures.dataset[chunk]

            subexposures.dataset[chunk] = data + dc_map.reshape(
                dc_map.shape + (1,) * (data.ndim - dc_map.ndim)
            )
        subexposures.output.flush()

    def dark_current(self, parameters, subexposures):
        """
        Dark current rate.

        :meth:`model` multiplies it by the integration time of each
        sub-exposure and adds it. A subclass changes where the rate comes from
        by redefining this method.

        Parameters
        ----------
        parameters: dict
            channel parameters dictionary, with ``dc_mean`` under ``detector``
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal, for the shape of a map

        Returns
        -------
        :class:`~astropy.units.Quantity`
            the rate, in ct/s: one value for every pixel, or one per pixel

        Examples
        --------
        >>> rate = AddConstantDarkCurrent().dark_current(
        ...     {"detector": {"dc_mean": 2 * u.ct / u.s}}, None
        ... )  # doctest: +ELLIPSIS
        ...dark current: 2.0 ct / s...
        >>> rate
        <Quantity 2. ct / s>
        """
        dc = parameters["detector"]["dc_mean"].astype(np.float64)
        dc = check_units(dc, "ct/s")
        self.info(f"dark current: {dc}")
        return dc

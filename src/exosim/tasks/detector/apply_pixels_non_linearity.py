import numpy as np

from exosim.models.signal import Counts
from exosim.tasks.task import Task
from exosim.utils.iterators import iterate_over_chunks


class ApplyPixelsNonLinearity(Task):
    r"""
    Given the pixel non-linearity parameters,
    this Task correct the ideal measured signal rate to the pixel linearity.

    .. math::
        Q_{det} = Q \cdot (a + b \cdot Q + c \cdot Q^2 + d \cdot Q^3 + e \cdot Q^4)

    The input is a dictionary with a `map` keyword containing an array with the coefficients for each pixel.
    The map shape is (coefficient order, n_pixels_y, n_pixels_x): the first axis
    runs over the polynomial coefficients :math:`a_0, a_1, \dots`, the other two
    over the detector pixel grid.

    The user can list any number of coefficients, that will be parsed in the following model

    .. math::
        Q_{det} = Q \cdot (a_0 + \sum_i a_i \cdot Q^i)

    """

    def __init__(self):
        """
        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        parameters: dict
            channel parameters dictionary
        """

        self.add_task_param("subexposures", " ")
        self.add_task_param("parameters", "channel non linearity dictionary")

    def execute(self):
        self.info("applying pixel non-linearity map")
        subexposures = self.get_task_param("subexposures")
        parameters = self.get_task_param("parameters")

        self.model(subexposures, parameters)

    def model(self, subexposures: Counts, parameters: dict) -> None:
        pnl_map = parameters["map"][:]
        n_terms = len(pnl_map)

        for chunk in iterate_over_chunks(
            subexposures.dataset, desc="applying pixel non-linearity map"
        ):
            data = subexposures.dataset[chunk]
            if n_terms == 0:
                subexposures.dataset[chunk] = np.zeros_like(data)
                continue
            # Evaluate Q * (a_0 + a_1*Q + ... + a_{n-1}*Q^{n-1}) via Horner's
            # method with broadcasting instead of repeated np.repeat/powers.
            npl = np.broadcast_to(pnl_map[-1], data.shape).copy()
            for i in range(n_terms - 2, -1, -1):
                npl *= data
                npl += pnl_map[i]
            npl *= data
            subexposures.dataset[chunk] = npl
        subexposures.output.flush()

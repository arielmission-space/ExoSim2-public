import numpy as np
from numba import jit

from exosim.output import Output
from exosim.tasks.task import Task
from exosim.utils import RunConfig
from exosim.utils.checks import check_units
from exosim.utils.iterators import iterate_over_chunks


class AddKTC(Task):
    """
    It adds the ktc bias to the sub-exposures.
    This Task produces a new random offset map for each ramp,
    and it adds it to the sub-exposures of the same ramp.
    If an output group is provided, it saves all the random seeds used.

    Every offset map is drawn from :attr:`RunConfig.random_generator <exosim.utils.run_config.RunConfigInit.random_generator>`, so the
    result depends only on ``RunConfig.random_seed``: two runs with the same
    seed give the same sub-exposures.

    """

    def __init__(self):
        """
        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        parameters: dict
            channel parameters dictionary
        state_machine: :class:`numpy.ndarray`
            array indicating the exposures number of each sub-exposure.
        output: :class:`~exosim.output.output.Output` (optional)
            output file
        """

        self.add_task_param("subexposures", "sub-exposures cached signal")
        self.add_task_param("parameters", "channel parameters dictionary")
        self.add_task_param("state_machine", "ramp state machine")
        self.add_task_param("output", "output file", None)

    def execute(self):
        self.info("adding reset bias")
        subexposures = self.get_task_param("subexposures")
        parameters = self.get_task_param("parameters")
        state_machine = self.get_task_param("state_machine")
        output = self.get_task_param("output")

        ktc_std = parameters["detector"]["ktc_sigma"].astype(np.float64)
        ktc_std = check_units(ktc_std, "ct").value

        offset = RunConfig.random_generator.normal(
            0,
            ktc_std,
            (subexposures.dataset.shape[1], subexposures.dataset.shape[2]),
        )

        random_seeds = []

        for chunk in iterate_over_chunks(subexposures.dataset, desc="adding ktc noise"):
            if state_machine[chunk[0].start - 1] != state_machine[chunk[0].start]:
                offset = RunConfig.random_generator.normal(
                    0,
                    ktc_std,
                    (
                        subexposures.dataset.shape[1],
                        subexposures.dataset.shape[2],
                    ),
                )

            chunk_states = state_machine[chunk[0]]
            new_offsets = self.draw_ramp_offsets(
                chunk_states,
                ktc_std,
                (subexposures.dataset.shape[1], subexposures.dataset.shape[2]),
            )
            subexposures.dataset[chunk], offset = self.add_offset(
                subexposures.dataset[chunk],
                chunk_states,
                offset,
                new_offsets,
            )
            random_seeds.append(RunConfig.random_seed)
        subexposures.output.flush()

        if output and issubclass(output.__class__, Output):
            out_grp = output.create_group("kTC noise")
            out_grp.write_list("random_seed", random_seeds)
            out_grp.write_array("chunks_index", np.arange(len(random_seeds)))

    @staticmethod
    def draw_ramp_offsets(
        state_machine: np.ndarray, bias_std: float, shape: tuple
    ) -> np.ndarray:
        """
        Draws the offset maps of the ramps that start inside a chunk.

        A ramp starts at every sub-exposure whose state differs from the one
        before it. The maps are drawn here, from
        :attr:`RunConfig.random_generator <exosim.utils.run_config.RunConfigInit.random_generator>`, and not inside :meth:`add_offset`:
        numba has its own random generator, which ``RunConfig.random_seed``
        does not set, so maps drawn there changed from run to run.

        Parameters
        ----------
        state_machine: :class:`numpy.ndarray`
            ramp number of each sub-exposure of the chunk
        bias_std: float
            standard deviation of the kTC offset, in counts
        shape: tuple
            shape of one sub-exposure (spatial, spectral)

        Returns
        -------
        :class:`numpy.ndarray`
            one offset map for each ramp start after the first sub-exposure of
            the chunk, in order, with shape ``(n, *shape)``. ``n`` can be zero;
            the generator is then not used.

        Examples
        --------
        >>> AddKTC.draw_ramp_offsets(
        ...     np.array([0, 0, 1, 1, 2]), 1.0, (2, 3)
        ... ).shape
        (2, 2, 3)
        """
        n_new = int(np.count_nonzero(state_machine[1:] != state_machine[:-1]))
        if n_new == 0:
            return np.zeros((0, *shape), dtype=np.float64)
        return RunConfig.random_generator.normal(0, bias_std, (n_new, *shape))

    @staticmethod
    @jit(nopython=True, cache=True)
    def add_offset(
        dset: np.ndarray,
        state_machine: np.ndarray,
        offset: np.ndarray,
        new_offsets: np.ndarray,
    ):
        """
        Adds the kTC offset of its ramp to each sub-exposure of a chunk.

        Parameters
        ----------
        dset: :class:`numpy.ndarray`
            sub-exposures of the chunk, shape (time, spatial, spectral)
        state_machine: :class:`numpy.ndarray`
            ramp number of each sub-exposure of the chunk
        offset: :class:`numpy.ndarray`
            offset map of the ramp of the first sub-exposure
        new_offsets: :class:`numpy.ndarray`
            offset maps of the ramps starting later in the chunk, in order, as
            given by :meth:`draw_ramp_offsets`

        Returns
        -------
        tuple
            the sub-exposures with the offsets added, and the offset map of the
            last ramp, to carry into the next chunk
        """
        dset = dset.astype(np.float64)
        state_machine = state_machine.astype(np.int64)
        offset = offset.astype(np.float64)

        dset[0] += offset
        k = 0
        for i in range(1, dset.shape[0]):
            if state_machine[i] != state_machine[i - 1]:
                offset = new_offsets[k].astype(np.float64)
                k += 1
            dset[i] += offset
        return dset, offset

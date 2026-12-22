from tqdm.auto import tqdm

from exosim.models.signal import Adu
from exosim.tasks.task import Task
from exosim.utils.iterators import iterate_over_chunks


class MergeGroups(Task):
    """
    It averages the NDRs of the same group.
    """

    def __init__(self):
        """
        Parameters
        ----------
        subexposures: :class:`~exosim.models.signal.Counts`
            sub-exposures cached signal
        n_groups: int
            number of groups in the same exposure
        n_ndrs: int
            number of ndrs to merge in the same group
        ndrs: :class:`~exosim.models.signal.Counts`
            ndrs cached signal'
        """
        self.add_task_param("subexposures", " ")
        self.add_task_param("n_groups", " ")
        self.add_task_param("n_ndrs", " ")
        self.add_task_param("output", "output file", None)

    def execute(self):
        self.info("merging groups")
        subexposures = self.get_task_param("subexposures")
        n_groups = self.get_task_param("n_groups")
        n_ndrs = self.get_task_param("n_ndrs")
        output = self.get_task_param("output")

        n_frames = subexposures.dataset.shape[0]
        if n_ndrs > 1 and n_frames != n_groups * n_ndrs:
            self.error(
                f"cannot merge {n_frames} sub-exposures into {n_groups} groups "
                f"of {n_ndrs} NDRs ({n_groups * n_ndrs} expected)"
            )
            raise ValueError(
                f"sub-exposure count ({n_frames}) is not n_groups * n_ndrs "
                f"({n_groups} * {n_ndrs})"
            )

        merged_ndrs = Adu(
            spectral=subexposures.spectral,
            time=subexposures.time[0::n_ndrs],
            data=None,
            spatial=subexposures.spatial,
            shape=(
                subexposures.dataset.shape[0] // n_ndrs,
                subexposures.dataset.shape[1],
                subexposures.dataset.shape[2],
            ),
            cached=True,
            output=output,
            dataset_name="NDRs",
            output_path=None,
            metadata=subexposures.metadata,
            dtype=subexposures.dataset[0, 0, 0].dtype,
        )

        if n_ndrs > 1:
            # Batch whole groups sized to the source chunking to reduce HDF5 I/O.
            src_chunk = (
                subexposures.dataset.chunks[0]
                if subexposures.dataset.chunks is not None
                else n_ndrs
            )
            groups_per_batch = max(1, src_chunk // n_ndrs)
            ny = subexposures.dataset.shape[1]
            nx = subexposures.dataset.shape[2]
            for g0 in tqdm(range(0, n_groups, groups_per_batch), desc="merging groups"):
                g1 = min(g0 + groups_per_batch, n_groups)
                block = subexposures.dataset[g0 * n_ndrs : g1 * n_ndrs]
                merged_ndrs.dataset[g0:g1] = (
                    block.reshape(g1 - g0, n_ndrs, ny, nx).sum(axis=1) / n_ndrs
                )
        else:
            for chunk in iterate_over_chunks(
                subexposures.dataset, desc="merging groups"
            ):
                merged_ndrs.dataset[chunk] = subexposures.dataset[chunk]
        merged_ndrs.output.flush()

        self.set_output(merged_ndrs)

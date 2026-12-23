import os
import tempfile

import exosim.log as log
from exosim.plots import products
from exosim.utils import RunConfig
from exosim.utils.timed_class import TimedClass

from .create_focal_plane import CreateFocalPlane
from .create_ndrs import CreateNDRs
from .create_sub_exposures import CreateSubExposures
from .radiometric_model import RadiometricModel


class SimulateObservation(TimedClass, log.Logger):
    """
    Pipeline to run a full observation from options file to final NDRs.
    The pipeline includes the following steps:
    1. Create the focal plane using :class:`~exosim.recipes.create_focal_plane.CreateFocalPlane`
    2. Run the radiometric model using :class:`~exosim.recipes.radiometric_model.RadiometricModel`
    3. Create the sub-exposures using :class:`~exosim.recipes.create_sub_exposures.CreateSubExposures`
    4. Create the NDRs using :class:`~exosim.recipes.create_ndrs.CreateNDRs`
    5. Optionally, generate plots at each stage if a plots directory is provided.
    6. Clean up temporary files created during the process.

    Parameters
    ----------
    options_file: str
        Path to the options file.
    output_file: str
        Path to the output file. This will contain the final NDRs.
    plots_dir: str, optional
        Directory to save the plots. If None, no plots are saved. Default is None.
    n_job: int, optional
        Number of parallel jobs to run. Default is 1.
    random_seed: int, optional
        Random seed for reproducibility. Default is None.

    Attributes
    ----------
    options_file: str
        Path to the options file.
    output_file: str
        Path to the output file. This will contain the final NDRs.
    plots_dir: str, optional
        Directory to save the plots. If None, no plots are saved. Default is None.

    Examples
    --------
    >>> from exosim.recipes import SimulateObservation
    >>> full_observation = SimulateObservation(
    ...     options_file="path/to/options_file.yaml",
    ...     output_file="path/to/output_file.h5",
    ...     plots_dir="path/to/plots_dir",
    ...     n_job=4,
    ...     random_seed=42,
    ... )

    """

    def __init__(
        self,
        options_file: str,
        output_file: str,
        plots_dir: str | None = None,
        n_job: int = 1,
        random_seed=None,
    ):
        """
        Parameters
        ----------
        options_file: str
            Path to the options file.
        output_file: str
            Path to the output file. This will contain the final NDRs.
        plots_dir: str, optional
            Directory to save the plots. If None, no plots are saved. Default is None.
        n_job: int, optional
            Number of parallel jobs to run. Default is 1.
        random_seed: int, optional
            Random seed for reproducibility. Default is None.
        """
        super().__init__()
        self.options_file = options_file
        self.output_file = output_file
        self.plots_dir = plots_dir
        RunConfig.n_job = n_job
        if self.plots_dir is not None and not os.path.exists(self.plots_dir):
            os.makedirs(self.plots_dir)
        if random_seed is not None:
            RunConfig.random_seed = random_seed
        self.info(
            f"Running SimulateObservation with:\n options_file: {self.options_file}\n output_file: {self.output_file}\n plots_dir: {self.plots_dir}\n n_job: {RunConfig.n_job}\n random_seed: {RunConfig.random_seed}"
        )

    def main(self):
        """
        Run the full observation pipeline.

        The focal plane and the sub-exposures are written in a temporary folder
        beside the output file, on the same disk, and removed at the end, also
        when a recipe fails. Only the NDRs are kept, in ``output_file``.
        """
        self.announce("Starting SimulateObservation pipeline")
        out_dir = os.path.dirname(os.path.abspath(self.output_file))
        with tempfile.TemporaryDirectory(prefix=".exosim-", dir=out_dir) as tmp:
            focal_plane_file = os.path.join(tmp, "focal_plane.h5")
            sub_exposures_file = os.path.join(tmp, "sub_exposures.h5")
            self._run(focal_plane_file, sub_exposures_file)
            self.info("Cleaning up temporary files")

    def _run(self, focal_plane_file: str, sub_exposures_file: str) -> None:
        # create focal plane
        CreateFocalPlane(self.options_file, focal_plane_file)
        if self.plots_dir is not None:
            products.plot_focal_plane(focal_plane_file, self.plots_dir)

        # run radiometric model
        RadiometricModel(self.options_file, focal_plane_file)
        if self.plots_dir is not None:
            products.plot_radiometric(focal_plane_file, self.plots_dir)

        # create Sub-Exposures
        CreateSubExposures(
            input_file=focal_plane_file,
            output_file=sub_exposures_file,
            options_file=self.options_file,
        )
        if self.plots_dir is not None:
            products.plot_subexposures(
                sub_exposures_file, os.path.join(self.plots_dir, "subexposures")
            )

        # create NDRs
        CreateNDRs(
            input_file=sub_exposures_file,
            output_file=self.output_file,
            options_file=self.options_file,
        )
        if self.plots_dir is not None:
            products.plot_ndrs(self.output_file, os.path.join(self.plots_dir, "ndrs"))

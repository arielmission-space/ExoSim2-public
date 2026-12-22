import logging
import os

import click
from rich_click import RichGroup

from exosim import __version__
from exosim.log import add_log_file, set_log_level
from exosim.utils import RunConfig


def _recipes():
    """Import ``exosim.recipes`` lazily so ``exosim --help`` stays fast."""
    mod = globals().get("recipes")
    if mod is None:
        import exosim.recipes as mod

        globals()["recipes"] = mod
    return mod


def __getattr__(name: str):
    if name == "recipes":
        return _recipes()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Logger configuration
code_name_and_version = f"ExoSim {__version__}"


# Common options decorator for shared command-line arguments
def common_options(func):
    """Decorator to add common options to commands."""
    options = [
        click.option(
            "-c",
            "--configuration",
            "conf",
            required=True,
            type=click.Path(exists=True),
            help="Input configuration file to pass.",
        ),
        click.option(
            "-o",
            "--output",
            "output",
            required=True,
            type=click.Path(),
            help="Output file.",
        ),
        click.option(
            "--nThreads",
            "numberOfThreads",
            required=False,
            type=int,
            default=None,
            help="Number of threads for parallel processing.",
        ),
        click.option(
            "--seed",
            "seed",
            required=False,
            type=int,
            default=None,
            help="Random seed. It replaces the random_seed of the configuration file.",
        ),
        click.option(
            "-d",
            "--debug",
            is_flag=True,
            help="Enable debug mode.",
        ),
        click.option(
            "-l",
            "--logger",
            is_flag=True,
            help="Save log file.",
        ),
        click.option(
            "-P",
            "--plot",
            is_flag=True,
            help="Save plots.",
        ),
    ]
    for option in reversed(options):  # Add options in correct order
        func = option(func)
    return func


@click.group(cls=RichGroup)
@click.version_option(
    version=__version__,
    prog_name="ExoSim",
    message="%(prog)s v%(version)s",
)
def cli():
    """ExoSim CLI - A simulation toolkit for exoplanet characterisation."""


@cli.command()
@common_options
@click.option(
    "--plot-scale",
    default="linear",
    type=click.Choice(["linear", "dB"], case_sensitive=False),
    show_default=True,
    help="Plot scale. Can be 'linear' or 'dB'.",
)
def focalplane(conf, output, numberOfThreads, seed, debug, logger, plot, plot_scale):
    """Create and plot the focal plane."""
    _set_log(debug, logger, output)
    _set_threads(numberOfThreads)
    _set_seed(seed)

    _recipes().CreateFocalPlane(options_file=conf, output_file=output)

    if plot:
        _plot_focal_plane(output, plot_scale)


@cli.command()
@common_options
def radiometric(conf, output, numberOfThreads, seed, debug, logger, plot):
    """Create a radiometric model."""
    _set_log(debug, logger, output)
    _set_threads(numberOfThreads)
    _set_seed(seed)

    _recipes().RadiometricModel(options_file=conf, output_file=output)

    if plot:
        _plot_radiometric(output)


@cli.command()
@common_options
@click.option(
    "-i",
    "--input",
    "input",
    required=True,
    type=click.Path(exists=True),
    help="Input file.",
)
@click.option(
    "--chunk-size",
    default=2,
    type=float,
    show_default=True,
    help="H5 file chunk size.",
)
def subexposures(
    conf, input, output, numberOfThreads, seed, debug, logger, plot, chunk_size
):
    """Create and plot sub-exposures."""
    _set_log(debug, logger, output)
    _set_threads(numberOfThreads)
    _set_seed(seed)
    RunConfig.chunk_size = chunk_size

    _recipes().CreateSubExposures(
        options_file=conf, input_file=input, output_file=output
    )

    if plot:
        _plot_subexposures(output)


@cli.command()
@common_options
@click.option(
    "-i",
    "--input",
    "input",
    required=True,
    type=click.Path(exists=True),
    help="Input file.",
)
@click.option(
    "--chunk-size",
    default=2,
    type=float,
    show_default=True,
    help="H5 file chunk size.",
)
def ndrs(conf, input, output, numberOfThreads, seed, debug, logger, plot, chunk_size):
    """Create and plot NDRs."""
    _set_log(debug, logger, output)
    _set_threads(numberOfThreads)
    _set_seed(seed)
    RunConfig.chunk_size = chunk_size

    _recipes().CreateNDRs(options_file=conf, input_file=input, output_file=output)

    if plot:
        _plot_ndrs(output)


# Support functions for shared behaviour
def _set_log(debug, log, output):
    """Configure logging based on options."""
    if debug:
        set_log_level(logging.DEBUG)
    if log:
        log_file = "exosim.log"
        if output:
            log_dir = os.path.dirname(output)
            log_file = os.path.join(log_dir, "exosim.log")
        try:
            add_log_file(fname=log_file)
        except PermissionError:
            add_log_file(fname="exosim.log")


def _set_threads(numberOfThreads):
    """Set the number of threads for parallel processing."""
    if numberOfThreads:
        RunConfig.n_job = numberOfThreads


def _set_seed(seed):
    """
    Set the random seed given on the command line.

    A seed set here wins over the ``random_seed`` of the configuration file
    (see :meth:`~exosim.utils.run_config.RunConfigInit.apply_config_seed`).
    ``None`` leaves the choice to the configuration file.
    """
    if seed is not None:
        RunConfig.random_seed = seed


# Plot functions for specific outputs: the figures are chosen in
# exosim.plots.products, and written in a "plots" folder next to the output.
def _plots_dir(output):
    dir_name = os.path.join(os.path.dirname(output), "plots")
    os.makedirs(dir_name, exist_ok=True)
    return dir_name


def _plot_focal_plane(output, scale):
    """Generate focal plane plots."""
    from exosim.plots import products

    products.plot_focal_plane(output, _plots_dir(output), scale=scale)


def _plot_radiometric(output):
    """Generate radiometric model plots."""
    from exosim.plots import products

    products.plot_radiometric(output, _plots_dir(output))


def _plot_subexposures(output):
    """Generate sub-exposures plots."""
    from exosim.plots import products

    products.plot_subexposures(output, _plots_dir(output))


def _plot_ndrs(output):
    """Generate NDRs plots."""
    from exosim.plots import products

    products.plot_ndrs(output, _plots_dir(output))


if __name__ == "__main__":
    cli()

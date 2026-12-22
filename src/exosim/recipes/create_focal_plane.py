from collections import OrderedDict

import astropy.units as u

import exosim.log as log
import exosim.tasks.parse as parse
import exosim.utils as utils
from exosim.models.channel import Channel
from exosim.output import Output, SetOutput
from exosim.utils.ascii_arts import astronomer1
from exosim.utils.channels import channels_by_name
from exosim.utils.output_cleaners import prune_output
from exosim.utils.prepare_recipes import (
    start_recipe,
)
from exosim.utils.timed_class import TimedClass
from exosim.utils.types import OutputType


class CreateFocalPlane(TimedClass, log.Logger):
    """
    Pipeline to create the instrument focal planes.
    This pipeline loads the configuration file and produces an output, if indicated,
    where all the products are stored.
    It loads the source SED and the foregrounds and, after the optical chain production,
    it estimates the focal plane for the source and for the foregrounds.

    Attributes
    ------------
    mainConfig: dict
        This is parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
    output: :class:`~exosim.output.output.Output` (optional)
        output file
    payloadConfig: dict
        payload configuration dictionary extracted from mainConfig`
    time: :class:`~astropy.units.Quantity`
        time grid.
    wl_grid: :class:`~numpy.ndarray` or :class:`~astropy.units.Quantity`
        wavelength grid.

    Examples
    --------

    >>> import exosim.recipes as recipes
    >>> recipes.CreateFocalPlane(options_file= 'main _configuration.xml',
    >>>                          output_file = 'output_file.h5')

    """

    def __init__(
        self,
        options_file: str | dict,
        output_file: str,
        store_config: bool = False,
        slim_output: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        options_file: str or dict
            input configuration file
        output_file: str
            output file
        store_config: bool
            store the input configuration into the output (default is False)
        slim_output: bool
            if True, only the focal plane data will be stored in the output file to reduce its size
        """
        super().__init__()

        self.mainConfig, self.payloadConfig = start_recipe(
            self, astronomer1, options_file, output_file
        )

        self.output = SetOutput(output_file)
        self.output_file = output_file

        # Initialize grids and pointing from configuration
        self._initialize_grids_and_pointing()

        self.standard_run(store_config=store_config, slim_output=slim_output)
        self.announce("ended")

    def _initialize_grids_and_pointing(self) -> None:
        """
        Initialize wavelength grid, time grid, and pointing from main configuration.

        Notes
        -----
        This method sets up:
        - self.wl_grid: Wavelength grid from wl_grid configuration
        - self.time_grid: Time grid from time_grid configuration, or default [0] * u.hr
        - self.pointing: Telescope pointing (RA, DEC) tuple, or None if not specified

        The wavelength grid is always required and must be present in the configuration.
        Time grid and pointing are optional with sensible defaults.
        """
        # Wavelength grid definition (required)
        if "wl_grid" in self.mainConfig:
            wl_min = self.mainConfig["wl_grid"]["wl_min"]
            wl_max = self.mainConfig["wl_grid"]["wl_max"]
            logbin_resolution = self.mainConfig["wl_grid"]["logbin_resolution"]
        else:
            # Fallback: infer the passband from the channel configuration, or
            # fall back to sensible defaults.
            wl_min, wl_max, logbin_resolution = 1.0 * u.um, 2.0 * u.um, 100
            self.warning(
                "no 'wl_grid' in the configuration; inferring the wavelength "
                "grid from the channel passbands"
            )
            # a best guess: channels that cannot be read by name leave the
            # defaults, and the error, if any, comes where they are used
            try:
                channels = list(
                    channels_by_name(self.payloadConfig.get("channel") or {}).values()
                )
            except ValueError:
                channels = []
            mins = [ch["wl_min"] for ch in channels if "wl_min" in ch]
            maxs = [ch["wl_max"] for ch in channels if "wl_max" in ch]
            if mins:
                wl_min = min(mins)
            if maxs:
                wl_max = max(maxs)
        self.wl_grid = utils.grids.wl_grid(wl_min, wl_max, logbin_resolution)
        self.debug(
            f"Wavelength grid initialized: {len(self.wl_grid)} bins from "
            f"{wl_min} to {wl_max}"
        )

        # Time grid definition (optional)
        if "time_grid" in self.mainConfig:
            self.time_grid = utils.grids.time_grid(
                self.mainConfig["time_grid"]["start_time"],
                self.mainConfig["time_grid"]["end_time"],
                self.mainConfig["time_grid"].get("low_frequencies_resolution", None),
            )
            self.debug(
                f"Time grid initialized with {len(self.time_grid)} points from "
                f"{self.mainConfig['time_grid']['start_time']} to "
                f"{self.mainConfig['time_grid']['end_time']}"
            )
        else:
            self.time_grid = [0] * u.hr
            self.debug("No time grid specified, using default [0] * u.hr")

        # Pointing definition (optional)
        if "pointing" in self.mainConfig:
            self.pointing = (
                self.mainConfig["pointing"]["ra"],
                self.mainConfig["pointing"]["dec"],
            )
            self.debug(
                f"Telescope pointing set to RA={self.pointing[0]}, DEC={self.pointing[1]}"
            )
        else:
            self.pointing = None
            self.debug("No telescope pointing specified")

    def standard_run(
        self, store_config: bool = False, slim_output: bool = False
    ) -> None:
        """
        It runs the focal plane pipeline, producing the output file.
        Parameters
        ----------
        store_config: bool
            if True, the input configuration is stored in the output file.
        slim_output: bool
            if True, only the necessary data will be stored in the output file to reduce its size
        """
        # starting the pipeline
        self.info("Focal plane pipeline started")
        with self.output.use(append=True, cache=True) as out:
            # store configuration
            if store_config:
                out.store_dictionary(self.mainConfig, "configuration")

            # common path and source preparation
            sources, common_path = self.prepare_environment(out)
            self.log_runtime("preparation ended time", "info")

            # instrument focal plane production
            self.create_channel_focal_planes(out, sources, common_path)

            if slim_output:
                prune_output(out, logger=self)

            self.log_runtime_complete("recipe ended", "info")

            self.info(f"output {self.output_file} size: {out.getsize():.3f}")

    def prepare_environment(
        self, out: Output, store: bool = True
    ) -> tuple[OrderedDict, OrderedDict]:
        """
        It prepares the input data to build the instrument focal planes: the
        sources and the foregrounds of the sky, and the common optical path of
        the telescope.

        Parameters
        ----------
        out: :class:`~exosim.output.output.OutputGroup`
            output group
        store: bool
            if ``True`` (default) the sources, foregrounds and telescope path
            are written in the ``sky`` and ``telescope`` groups of ``out``. With
            ``False`` they are computed in the same way but not written: useful
            when those groups would be deleted anyway, as ArielRad3 does when it
            prunes the output of each target.

        Returns
        -------
        dict
            sources dict
        `~collections.OrderedDict`
            common path dictionary
        """
        out_sky = out.create_group("sky") if store else None

        sources, for_contrib = {}, {}
        parsePath = parse.ParsePath()

        if "sky" in self.mainConfig:
            sky = self.mainConfig["sky"]

            # source preparation
            if "source" in sky:
                parseSources = parse.ParseSources()
                sources = parseSources(
                    parameters=sky["source"],
                    wavelength=self.wl_grid,
                    time=self.time_grid,
                    output=out_sky,
                )

            # foreground preparation
            if "foregrounds" in sky:
                for_contrib = parsePath(
                    parameters=sky["foregrounds"],
                    wavelength=self.wl_grid,
                    time=self.time_grid,
                    output=out_sky,
                    group_name="foregrounds",
                )

        # common optics preparation
        telescope_cfg = (
            self.payloadConfig.get("Telescope")
            if isinstance(self.payloadConfig, dict)
            else None
        )
        if telescope_cfg and "optical_path" in telescope_cfg:
            common_path = parsePath(
                parameters=telescope_cfg["optical_path"],
                wavelength=self.wl_grid,
                time=self.time_grid,
                output=out if store else None,
                light_path=for_contrib,
                group_name="telescope",
            )
        else:
            common_path = for_contrib
        return sources, common_path

    def run_channel(
        self,
        description: dict,
        common_path: OrderedDict,
        sources: dict,
        pointing: tuple[u.Quantity, u.Quantity] | None = None,
        out: OutputType = None,
    ) -> None:
        """
        It instantiates and runs the :class:`~exosim.models.channel.Channel` for the indicated channel`

        Parameters
        ----------
        description: dict
            channel description
        common_path: `~collections.OrderedDict`
            dictionary of contributes
        sources:  dict
            dictionary containing :class:`~exosim.models.signal.Sed`
        pointing: (:class:`astropy.units.Quantity`, :class:`astropy.units.Quantity`) (optional)
            telescope pointing direction, expressed ad a tuple of RA and DEC in degrees. Default is ``None``
        out: :class:`~exosim.output.output.OutputGroup (optional)`
            output group

        """
        # Ensure channel has a name
        if "value" not in description:
            # Try to infer a sensible name
            description["value"] = description.get("name", "channel")
        # Provide a minimal optical path if missing
        if "optical_path" not in description:
            description["optical_path"] = {
                "opticalElement": {
                    "default": {
                        "type": "lens",
                        "value": "default_lens",
                        "throughput": 1.0,
                    }
                }
            }
        channel = Channel(
            parameters=description,
            wavelength=self.wl_grid,
            time=self.time_grid,
            output=out,
        )
        channel.parse_path(light_path=common_path)
        channel.estimate_responsivity()
        channel.propagate_foreground()
        channel.define_sources(
            sources=sources,
        )
        channel.propagate_sources(Atel=self.payloadConfig["Telescope"]["Atel"])
        channel.create_focal_planes()
        # pixel response function (default) or sampled PSFs + IRF, see
        # ``<psf><population>``
        channel.populate_source_planes(pointing)

        channel.populate_foreground_focal_plane()

        channel.focal_plane.write()
        channel.frg_focal_plane.write()
        if channel.bkg_focal_plane:
            channel.bkg_focal_plane.write()

        for value in channel.frg_sub_focal_planes.values():
            value.write()

    def create_channel_focal_planes(
        self, out: Output, sources: dict, common_path: OrderedDict
    ) -> None:
        """
        Create focal planes for all channels in the payload configuration.
        """
        ch_out = out.create_group("channels")

        if isinstance(self.payloadConfig["channel"], OrderedDict):
            # Multiple channels configuration
            for ch in self.payloadConfig["channel"]:
                self.announce(f"channel {ch} started")
                self.run_channel(
                    self.payloadConfig["channel"][ch],
                    common_path,
                    sources,
                    self.pointing,
                    ch_out,
                )
                self.log_runtime(f"{ch} ended in", "info")
        else:
            # Single channel configuration
            channel_config = self.payloadConfig["channel"]
            channel_name = channel_config.get("value", "single_channel")

            self.run_channel(
                channel_config,
                common_path,
                sources,
                self.pointing,
                ch_out,
            )

            self.log_runtime(f"channel {channel_name} ended time", "info")

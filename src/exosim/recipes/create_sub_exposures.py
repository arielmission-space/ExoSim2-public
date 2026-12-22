import os

import h5py

import exosim.log as log
from exosim.models.signal import CountsPerSecond
from exosim.output import HDF5OutputGroup, SetOutput
from exosim.output.hdf5.utils import load_signal
from exosim.tasks.astrosignal import (
    ApplyAstronomicalSignal,
    FindAstronomicalSignals,
)
from exosim.tasks.subexposures import (
    AddForegrounds,
    ApplyQeMap,
    EstimatePointingJitter,
    InstantaneousReadOut,
    LoadILS,
    LoadQeMap,
    PrepareInstantaneousReadOut,
)
from exosim.utils.ascii_arts import astronomer2
from exosim.utils.channels import channels_by_name
from exosim.utils.iterators import iterate_over_chunks
from exosim.utils.klass_factory import find_and_run_task
from exosim.utils.prepare_recipes import (
    start_recipe,
)
from exosim.utils.timed_class import TimedClass


class CreateSubExposures(TimedClass, log.Logger):
    """
    Pipeline to create the focal planes sub-exposures.
    This pipeline loads the configuration file and the produced focal planes to produce the sub-exposures.
    It prepares the pointing jitter first, then it scales it to the instrument focal planes pixels.
    It estimates the detector reading scheme, considering instantaneous readout,
    and it produces the sub-exposures by jittering the focal planes.

    Attributes
    ------------
    input: str
        input file
    mainConfig: dict
        This is parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
    payloadConfig: dict
        payload configuration dictionary extracted from mainConfig
    jitter_spa: :class:`~astropy.units.Quantity`
        pointing jitter in the spatial direction expressed in units of :math:`deg`.
    jitter_spe: :class:`~astropy.units.Quantity`
        pointing jitter in the spectral direction expressed in units of :math:`deg`.


    Examples
    --------

    >>> import exosim.recipes as recipes
    >>> recipes.CreateSubExposures(input_file='./input_file.h5',
    >>>                            output_file = 'se_file.h5',
    >>>                            options_file='main _configuration.xml')


    """

    def __init__(
        self, input_file: str, output_file: str, options_file: str | dict
    ) -> None:
        """
        Parameters
        ----------
        input_file: str
            input file
        output_file: str
            output file
        options_file: str or dict
            input configuration file
        """

        super().__init__()
        self.input = input_file
        self.mainConfig, self.payloadConfig = start_recipe(
            self, astronomer2, options_file, output_file
        )

        self.jitter_spa, self.jitter_spe, self.jitter_time = None, None, None
        output = SetOutput(output_file)

        # prepare channel list
        with h5py.File(self.input, "r") as f:
            ch_list = list(f["channels"].keys())
            ch_list.sort()

        with output.use(append=True, cache=True) as out:
            # if jitter is requested, run the jitter task
            use_slicing = False
            if "jitter" in self.mainConfig:
                jitter_instance = find_and_run_task(
                    self.mainConfig["jitter"],
                    "jitter_task",
                    EstimatePointingJitter,
                )
                (
                    self.jitter_spa,
                    self.jitter_spe,
                    self.jitter_time,
                ) = jitter_instance(parameters=self.mainConfig, output_file=out)

                if "slicing" in self.mainConfig["jitter"]:
                    use_slicing = self.mainConfig["jitter"]["slicing"]

            output_grp = out.create_group("channels")
            instantaneousReadOut = InstantaneousReadOut()
            prepareInstantaneousReadOut = PrepareInstantaneousReadOut()
            addForegrounds = AddForegrounds()

            for ch in ch_list:
                self.announce(f"computing sub-exposure for {ch}")
                # prepare the output group
                ch_grp = output_grp.create_group(ch)

                # copy the simulation data from the input file to the output file
                sim_grp = self.copy_simulation_data(ch, ch_grp)

                # load the focal plane
                fp, frg_fp, bkg_fp = self.load_focal_plane(ch)

                ch_param = channels_by_name(self.payloadConfig["channel"])[ch]

                # prepare the readout task
                (
                    readout_parameters,
                    integration_time,
                ) = prepareInstantaneousReadOut(
                    main_parameters=self.mainConfig,
                    parameters=ch_param,
                    focal_plane=fp,
                    pointing_jitter=(
                        self.jitter_spa,
                        self.jitter_spe,
                        self.jitter_time,
                    ),
                    output_file=ch_grp,
                )

                # run the readout task
                out_se = instantaneousReadOut(
                    parameters=ch_param,
                    focal_plane=fp,
                    readout_parameters=readout_parameters,
                    pointing_jitter=(
                        self.jitter_spa,
                        self.jitter_spe,
                        self.jitter_time,
                    ),
                    slicing=use_slicing,
                    output_file=ch_grp,
                )

                # introducing the astronomical signal
                ils, timeline = None, None

                findAstronomicalSignals = FindAstronomicalSignals()
                applyAstronomicalSignal = ApplyAstronomicalSignal()
                sky_params = self.mainConfig.get("sky", {})
                astrosignals = findAstronomicalSignals(
                    sky_parameters=sky_params,
                )
                for source, signals in astrosignals.items():
                    astro_grp = ch_grp.create_group("Astrosignal")
                    source_grp = astro_grp.create_group(source)
                    # TODO what if different signals are found for the same source with the same name?
                    for signal, params in signals.items():
                        signal_grp = source_grp.create_group(signal)
                        self.info(f"{source}-{signal} astronomical signal found.")

                        # load the instrument line shape
                        ils_instance = find_and_run_task(
                            ch_param["detector"], "ils_task", LoadILS
                        )
                        ils = (
                            ils_instance(
                                input_file=self.input,
                                ch_param=ch_param,
                                wl_grid=fp.spectral * fp.spectral_units,
                            )
                            if ils is None
                            else ils
                        )

                        # prepare the timeline for the astronomical signal as the middle of each sub-exposure
                        timeline = (
                            (out_se.time * out_se.time_units + integration_time / 2)
                            if timeline is None
                            else timeline
                        )

                        # estimating the signal model
                        signal_task = params["task"]()
                        model_timeline, signal_model = signal_task(
                            timeline=timeline,
                            wl_grid=fp.spectral * fp.spectral_units,
                            ch_parameters=ch_param,
                            source_parameters=params["parsed_parameters"],
                            output=signal_grp,
                        )

                        # load the source flux to weight the signal model
                        with h5py.File(self.input, "r") as f:
                            source_dic = f[f"channels/{ch}/sources/{source}"]
                            flux = source_dic["data"][0, 0]

                        # apply the signal model to the sub-exposures
                        out_se = applyAstronomicalSignal(
                            model=signal_model,
                            subexposures=out_se,
                            focal_plane=fp,
                            ils=ils,
                            timeline=model_timeline,
                            source=params,
                            source_flux=flux,
                            ch_parameters=ch_param,
                            pointing=(
                                self.mainConfig["pointing"]["ra"],
                                self.mainConfig["pointing"]["dec"],
                            ),
                        )

                # adding background stars if any
                add_background_to_se = False
                if "add_background_to_se" in ch_param["detector"]:
                    if ch_param["detector"]["add_background_to_se"]:
                        add_background_to_se = True
                else:
                    if bkg_fp:
                        self.warning(
                            "No indication for adding background found. Adding them by default."
                        )
                        add_background_to_se = True

                if bkg_fp and add_background_to_se:
                    bkg_se = instantaneousReadOut(
                        parameters=ch_param,
                        focal_plane=bkg_fp,
                        readout_parameters=readout_parameters,
                        pointing_jitter=(
                            self.jitter_spa,
                            self.jitter_spe,
                            self.jitter_time,
                        ),
                        dataset_name="sub_exposures_bkg",
                        output_file=ch_grp,
                    )

                    for chunk in iterate_over_chunks(
                        out_se.dataset, desc="adding background stars"
                    ):
                        out_se.dataset[chunk] += bkg_se.dataset[chunk]
                    out_se.output.flush()

                # add the foregrounds to the sub-exposures
                if self._wants_foregrounds(ch_param):
                    out_se = addForegrounds(
                        subexposures=out_se,
                        frg_focal_plane=frg_fp,
                        integration_time=integration_time,
                    )

                out_se = self._apply_qe_map(out_se, ch_param, fp, sim_grp)
                # store the results in output
                out_se.write()

                self.log_runtime(f"{ch} ended in", "info")

            self.info(f"output {output_file} size: {out.getsize():.3f}")
        self.log_runtime_complete("recipe ended", "info")
        self.announce("ended")

    def _wants_foregrounds(self, ch_param: dict) -> bool:
        """
        Whether the foregrounds go into the sub-exposures of a channel.

        It reads ``add_foregrounds_to_se`` in the ``detector`` section of the
        channel. When the keyword is missing, the foregrounds are added, as
        the documentation says, with a warning.

        Parameters
        ----------
        ch_param: dict
            channel description

        Returns
        -------
        bool
            True if the foregrounds are to be added
        """
        detector = ch_param.get("detector", {})
        if "add_foregrounds_to_se" not in detector:
            self.warning(
                "No indication for adding foregrounds found. Adding them by default."
            )
            return True
        return bool(detector["add_foregrounds_to_se"])

    def _apply_qe_map(self, out_se, ch_param: dict, fp, sim_grp):
        """
        Apply the quantum-efficiency variation map of a channel, if it has one.

        A channel has a map when its ``detector`` section names a
        ``qe_map_task`` or a ``qe_map_filename`` (read by the default
        :class:`~exosim.tasks.subexposures.load_qe_map.LoadQeMap`). Without
        either, the sub-exposures are returned unchanged. Errors raised while
        loading or applying a map are not caught: a map that was asked for and
        cannot be used stops the run, rather than being skipped.

        Parameters
        ----------
        out_se: :class:`~exosim.models.signal.Counts`
            sub-exposures of the channel
        ch_param: dict
            channel description
        fp: :class:`~exosim.models.signal.Signal`
            focal plane, for its time grid
        sim_grp: :class:`~exosim.output.output.OutputGroup`
            group where the map is stored

        Returns
        -------
        :class:`~exosim.models.signal.Counts`
            the sub-exposures with the map applied, or unchanged
        """
        detector = ch_param.get("detector", {})
        if "qe_map_task" not in detector and "qe_map_filename" not in detector:
            self.warning("No quantum efficiency variation map detected")
            return out_se
        load_qe_map = find_and_run_task(detector, "qe_map_task", LoadQeMap)
        qe_map = load_qe_map(
            parameters=ch_param,
            time=fp.time * fp.time_units,
            output=sim_grp,
        )
        return ApplyQeMap()(subexposures=out_se, qe_map=qe_map)

    def load_focal_plane(self, ch: str) -> tuple[CountsPerSecond, CountsPerSecond]:
        """
        It loads the channel focal plane from the input file:

        Parameters
        ----------
        ch: str
            channel name

        Returns
        -------
        :class:`~exosim.models.signal.CountsPerSecond`
            focal plane
        :class:`~exosim.models.signal.CountsPerSecond`
            foreground focal plane
        :class:`~exosim.models.signal.CountsPerSecond`
            bkg focal plane"""
        with h5py.File(self.input, "r") as f:
            file_path = os.path.join("channels", ch)
            fp = load_signal(f[os.path.join(file_path, "focal_plane")])
            frg_fp = load_signal(f[os.path.join(file_path, "frg_focal_plane")])
            try:
                bkg_fp = load_signal(f[os.path.join(file_path, "bkg_focal_plane")])
            except KeyError:
                bkg_fp = None

        self.debug(f"focal planes loaded from {ch}")

        return fp, frg_fp, bkg_fp

    def copy_simulation_data(self, ch: str, ch_grp: HDF5OutputGroup) -> HDF5OutputGroup:
        """
        It copies relevant data from the input file into the output one.
        The copied data are: `info`, `qe_map`, `efficiency` and `responsivity`.

        Parameters
        ----------
        ch: str
            channel name
        ch_grp: :class:`~exosim.output.hdf5.hdf5.HDF5OutputGroup`
            output file

        Returns
        --------
        :class:`~exosim.output.hdf5.hdf5.HDF5OutputGroup`
            output group

        """
        sim_grp = ch_grp.create_group("simulation_data")

        with h5py.File(self.input, "r") as f:
            # copy the original data info
            f.copy("info", sim_grp._entry, name="focal_plane_info")

            # copy simulation data
            file_path = os.path.join("channels", ch)
            for info in ["efficiency", "responsivity"]:
                try:
                    f.copy(os.path.join(file_path, info), sim_grp._entry)
                    self.debug(f"{info} data copied to output")
                except KeyError:
                    continue
        return sim_grp

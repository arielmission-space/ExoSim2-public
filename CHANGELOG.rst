===========
Changelog
===========

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog (keepachangelog_), and this project adheres
to Semantic Versioning (semver_).

Unreleased changes live as fragments in ``changelog.d/`` and are merged here by
``nox -s release``. See ``docs/source/contributing/releasing.rst``.

.. scriv-insert-here

.. _changelog-2.5.1:

[2.5.1_] - Foregrounds with more than one thread
================================================

**Results that change.** Only those computed with more than one thread
(``--nThreads`` or ``n_job`` greater than 1), where a foreground could be wrong by a
large factor. Make those focal planes again, with the files that come from them.

**What may need a change in your code.** A script that reads ``jit_indexes`` from the
sub-exposure or NDR files stops working: see below where to find the same steps.

Removed
-------

- **The sub-exposure and NDR files no longer contain** ``jit_indexes``. It listed
  the jitter steps of each sub-exposure, one dataset for each of them, and
  nothing in ExoSim read it. In the example the datasets go from about 10,600 to
  300, and each file is 46 MB smaller; all the others are the same as before. The
  steps of a sub-exposure go from ``ndr_start_cumulative_sequence`` to
  ``ndr_end_cumulative_sequence``, not included, which are still in
  ``instantaneous_readout_params`` of the sub-exposure file. Files written by
  earlier versions can still be used to create the NDRs.

Fixed
-----

- Foregrounds: with more than one thread (``--nThreads`` or ``n_job`` greater
  than 1), a foreground could be multiplied by the solid angle of another surface
  of the path, and be wrong by a large factor. It happened at random, in all the
  versions since 2.0.0-alpha.26. The focal planes made with more than one thread
  should be made again, with the files that come from them. With one thread, the
  default, the results do not change.

- Documentation: the API pages have their links to numpy, astropy, h5py and
  photutils again. ``conf.py`` tested the address of each index in a way that
  Read the Docs refuses, and left out the ones it could not reach. The links to
  the ExoSim classes work also when the code uses a shorter name, such as
  ``exosim.log.Logger``, and the wrong names in the docstrings are corrected.

- Changelog: corrected the versions affected by two bugs. The transit light
  curves computed with more than one thread could be wrong since 2.0.0-dev17,
  not since 2.2.0 (fixed in 2.4.3). The flux lost in the first and last pixel of
  a channel concerns only the versions from 2.2.5 to 2.4.3.

.. _changelog-2.5.0:

[2.5.0_] - Detector edges, seeds and speed
==========================================

Most of these changes come from an audit of the code of 2.4.3. Many of the bugs
gave no error, only a wrong number, so read the two lists below before upgrading.

**Results that change.** Consider repeating the simulations that depend on:

- the first and last pixel of a channel, which lost about 4.5% of the target's
  flux in the sub-exposures inside the window of the transit model (only with
  the versions from 2.2.5 to 2.4.3);
- apertures that sum a whole row or column, or centred on the PSF of a detector
  with an odd number of pixels;
- analytic Airy PSFs (tens of ppm), time-dependent PSFs, PAOS PSFs interpolated
  in time, or the ``ndimage.convolve`` pixel response;
- more than one channel with an analytic PSF, when they differ only in the
  oversampling or in a missing ``nzero``: one could take the table of the other;
- read or dark-current noise given only for some channels: the total noise of the
  others was NaN;
- the zodiacal light, in about one direction out of ten (3.4% at most);
- cosmic rays with the ``cross`` shape;
- a ``random_seed`` in the configuration file, which was not read before;
- ``spectral_binning_task`` with more than one channel, or a ``poly_degree``
  other than 2;
- spectra from ``DownloadSed``, which missed their last wavelength;
- multidimensional inputs with NaN.

**What may need a change in your code or commands:**

- ``--output`` is required by ``exosim focalplane``, ``radiometric``,
  ``subexposures`` and ``ndrs``;
- a custom task needs an ``execute`` method;
- ``RunConfig.__dict__()`` is now ``RunConfig.to_dict()``;
- values with a unit read from a YAML file are ``Quantity`` objects.

Added
-----

- ``--seed`` option for the ``exosim`` commands, and
  ``RunConfig.apply_config_seed``, which the recipes call with the
  ``random_seed`` of the main configuration file.
- ``exosim.utils.channels.channels_by_name``, which gives the channels of a
  payload as a mapping by name, also when the payload has one channel.
- ``exosim.log.level_from_environment``, the level named by
  ``EXOSIM_LOG_LEVEL``.

- ``nox -s test_fast`` runs the tests not marked ``slow``. The two tests that run
  the whole pipeline and every plotter on its output are enabled again, marked
  ``slow``, and now check that each expected figure is written.

- ``CreateFocalPlane.prepare_environment`` (and so ``RadiometricModel``) takes
  ``store=False`` to compute the sky sources, foregrounds and telescope path
  without writing the ``sky`` and ``telescope`` groups, for callers that would
  delete them anyway, such as ArielRad3 when it prunes the output of each
  target.

- ``Channel.parse_path`` has a ``store`` option (default ``True``). With
  ``store=False`` the optical path is computed and returned as before but its
  ``path`` group, one group per optical element, is not written; the channel
  efficiency is still written, since later steps read it back. ArielRad uses it
  for target lists whose channels are pruned anyway: about 1500 datasets and
  40 MB per target that nothing read.

- The optical elements loaded by ``LoadOpticalElement`` and
  ``LoadOpticalElementHDF5`` are kept in memory and reused when an element has
  the same inputs: parameters, table, grids and data files. A run over many
  targets no longer loads the same elements for each of them: with ArielRad, 128
  targets with 8 workers take 79 s instead of 86 s, with the same results.
  ``<cache>False</cache>`` in an element disables it; loaders written by the
  user are not cached unless they set ``cacheable = True``.
- ``exosim.utils.process_cache``: the cache shared by the PRF tables and the
  optical elements, and the digest of the inputs of a computation.

Changed
-------

- A YAML configuration is now turned into the element tree of the XML file it
  stands for and read by the XML code. The options it gives have the same
  shape as those of the XML file: a value with a unit is a ``Quantity``, not a
  ``{value, unit}`` mapping.
- ``ComputeObservationEfficiency`` accepts one efficiency per bin of the
  channel, as well as one for the whole channel.

- The jitter kernels of ``InstantaneousReadOut`` loop over the jitter positions
  first and over the pixels after, which makes them 2.5 to 4 times faster. The
  sub-exposures do not change.
- The numba functions of the tasks are compiled once and kept on disk, as those
  of the pixel response already were.
- ``check_units`` remembers the units it has already seen.
- ``CreateNDRs`` copies its output with the HDF5 library. The chunks and the
  attributes of the datasets are now kept in the copy.

- Clean-up without changes in the results: commented-out code, unused helpers
  (``CreateSubExposures.load_source`` and two private methods of
  ``AddGainDrift``) and needless copies of the data read from file are gone.

- ``Task`` is now a real abstract class. A task without an ``execute`` method
  raises ``TypeError`` when it is created; before, calling it did nothing and
  returned ``None``. Custom tasks written by users need an ``execute`` method,
  as the documentation already said.
- ``Task.__init__`` no longer resets the parameters, so a subclass can call
  ``super().__init__()`` before or after ``add_task_param``.

- The recipes start with one function, ``exosim.utils.prepare_recipes.start_recipe``,
  instead of repeating the same steps. ``RadiometricModel.compute_source_signals``
  and ``compute_foreground_signals`` keep their names and arguments and share one
  private method. The recipes and ``ExoSimTool`` read the channel descriptions
  with ``channels_by_name``. The results do not change.

- ``prune_output`` documents that compacting closes the file.

- ``AddReadNoiseMapNumpy``, ``AddDarkCurrentMapNumpy`` and
  ``ApplyDeadPixelMapNumpy`` no longer copy the loop of their base class: they
  redefine ``read_noise_sigma``, ``dark_current`` and ``alive_pixels_map``, which
  a custom task can redefine too. The random draws and the results do not change.

- ``ApplyIntraPixelResponseFunction`` logs how many negative values (FFT
  rounding) it sets to 1e-30.

- A copy of a ``Signal``, or the result of arithmetic on it, now has a metadata
  dictionary of its own. Before, a key set on the new signal also appeared on the
  original, but only when the original already had metadata.
- ``Sed``, ``Radiance``, ``CountsPerSecond``, ``Counts``, ``Adu`` and
  ``Dimensionless`` share one constructor, and the unit of each class is in one
  table, ``exosim.models.signal.signal_class``, used by arithmetic, copies and
  ``load_signal``. Data in a unit that cannot be converted raise
  ``astropy.units.UnitConversionError`` for every class: it is a ``UnitsError``,
  so code that catches either still works.

- The figures drawn for each product (focal plane, radiometric table,
  sub-exposures, NDRs) are chosen in one module, ``exosim.plots.products``. The
  command line, ``exosim-plot``, ``SimulateObservation`` and the MCP server call
  it, and keep their file names. The figures do not change.

- ``RunConfig.__dict__()`` is now ``RunConfig.to_dict()``. Redefining
  ``__dict__`` as a method broke ``vars(RunConfig)``.

- ``--output`` is required by ``exosim focalplane``, ``radiometric``,
  ``subexposures`` and ``ndrs``. Without it ``radiometric`` stopped with a
  ``TypeError`` after loading the configuration, and the other three ran and
  saved nothing.

- ``SubExposuresPlotter`` and ``NDRsPlotter`` share their code in
  ``exosim.plots.frames_plotter``. The figures do not change; each one is now
  closed once saved, so plotting many frames no longer keeps them all in memory.

- ``EstimatePlanetarySignal`` computes each distinct light curve once: the
  wavelengths with the same planet radius and limb darkening coefficients share
  it. With a flat spectrum, as in the example, one ``batman`` call per channel
  replaces one per wavelength (128 and 640), and the example sub-exposures take
  20 s instead of 68 s with 4 threads. The results are identical; a radius that
  changes at every wavelength gives the same number of calls as before.

- ``EstimateApertures`` raises ``ApertureConfigurationError`` for a wrong
  aperture description. It is a ``ValueError`` and, as before, an ``OSError``,
  so existing ``except OSError`` still works. An unknown ``auto_mode`` or a
  description with no mode is now reported as such; before, the task failed
  later with an ``UnboundLocalError``.

- The tests run in parallel, on up to 8 processes, with ``nox`` and with
  ``run_tests.py --parallel``. ``pytest`` alone no longer measures the coverage
  (``nox -s coverage`` does) and no longer shares one temporary folder between
  runs.
- The workflow tests fail when a recipe fails. They used to be skipped.
- ``exosim --help`` and the light MCP modules start faster: the recipes are
  imported when they are needed.
- Sub-exposures: the jitter kernel reads the focal plane rearranged by position
  inside the pixel, and is about 2.5 times faster with the same results. The
  integration time is applied in the same pass.
- NDRs: the working cube goes in a temporary file, chunks without cosmic rays
  are skipped (the random sequence does not change) and groups are merged
  several at a time.
- Analytic PSF computed on one quadrant, pixel non-linearity with Horner's
  method, real FFTs in ``fast_convolution``, and binning of several curves in
  one call. Results may change by rounding, about 1e-15.

- The deposit of a spectrum on one row (``_deposit_same_row``) takes half the
  time and gives the same plane bit for bit: the PRF value is computed for a
  whole block of rows first and added in a loop of its own, which the compiler
  vectorises better. An ArielRad target takes 3.7 s instead of 5.0 s, and a run
  of 128 targets with 8 workers 85 s instead of 105 s.

Removed
-------

- ``prune_output`` no longer has the step that was meant to keep only some
  products of each channel (``focal_plane``, ``efficiency``, ...). It looked for
  datasets, while ExoSim writes those products as groups, so it never removed
  anything from ExoSim outputs. The docstring now says what pruning does: it
  removes whole groups (``folders_to_remove`` at any depth, then the groups at
  the level of ``out`` that are not kept) and leaves the content of the
  channels as it is.

Fixed
-----

- The ``random_seed`` of the main configuration file was never read, so runs
  from the command line were not reproducible. Each recipe now uses it, unless
  a seed was set explicitly in Python or with ``--seed``. Runs whose
  configuration has a ``random_seed`` now give the same random draws every
  time, and different ones from before.
- ``integration_time_task`` and ``observation_efficiency_task`` chosen in the
  configuration crashed, and ``ComputeObservationEfficiencyFromDeadTime``, once
  chosen, was refused by its base class.
- The radiometric model crashed with a payload of one channel. Its aperture
  tables now go in the ``apertures`` folder, as with more channels.
- ``RadiometricModel.compute_sub_foregrounds_signals`` ignored its ``out``
  argument when the payload had more than one channel.
- In a payload where only some channels have read or dark-current noise, the
  total noise of the others was NaN (the photometer of the radiometric
  example). The missing terms now count as zero, so those totals are now
  numbers.
- An error while loading a quantum-efficiency map, such as a channel missing
  from the map file, was taken for a missing map and the map was skipped. It
  now stops the run.
- The radiometric model failed on permissions when the output file was given
  without a folder.
- A custom task file could give a class it only imports in place of the one
  it defines.
- Cached signals failed when one frame was larger than the chunk size.
- ``EXOSIM_LOG_LEVEL`` was overridden when ``exosim`` was imported.
- YAML configurations did not replace ``__ConfigPath__``, did not read
  ``ConfigPath`` or ``datafile``, and gave a value with a unit in a shape that
  depended on the order of its keys.

- ``spectral_binning_task`` was ignored when the payload had more than one
  channel. Each channel now uses its own, as documented.
- ``DownloadSed`` dropped the last wavelength of every spectrum, and could
  leave duplicates in a spectrum that was not sorted.
- The crop of the PAOS images made by ``LoadPsfPaosTimeInterp`` could move the
  PSF by one sub-pixel, because the width of the aperture was cut to an integer,
  and could keep a little less energy than the 99% asked for. The window is now
  centred on the PSF and contains the whole aperture.
- ``poly_degree`` in ``wl_solution`` was used to centre the pixel array but not
  for the wavelength solution, which was always of degree 2.
- A custom noise computed by a task removed from the radiometric table the
  columns of the contributions listed before it. The total noise was right.
- The size of the output files in the log took the bytes for bits (``Mbit``); it
  is now in bytes, MB, GB or TB.
- When a custom task is not found, the error now names the modules that could
  not be imported, which used to be skipped silently.

- The links of the documentation to the tasks pointed to modules with their old
  names.

- The zodiacal coefficient of a target is read from the map point nearest to it
  on the sky. Before, the search measured the distance in RA and Dec as if they
  were flat, and it could pick a point on the wrong side of RA 0/360 deg or one
  that is further away near the poles. With the default map this happens in
  about one direction out of ten. The coefficient changes by 0.2% in the median
  of those cases and by 3.4% at most.
- Zodiacal coordinates written in the XML file, ``<coordinates> (ra, dec)
  </coordinates>``, stopped the run with an error. They are now read in
  degrees.
- The documentation of the zodiacal model gave 3.52e-8 for the coefficient of
  the 270 K black body; the code uses 3.58e-8, the value of Mugnai et al.
  (2020), eq. 2.

- The apertures that sum a whole row or column (``spectral_mode`` ``row``,
  ``spatial_mode`` ``column`` and ``auto_mode`` ``full``) were centred on
  ``n / 2``, so they left out half of the first row or column of pixels: on a
  uniform background of 64 x 64 pixels, 1.6% of the signal. They are now
  centred on ``(n - 1) / 2`` and cover every pixel.
- The apertures centred on the PSF (``auto_mode`` ``elliptical``,
  ``rectangular`` and ``bin``) used ``n / 2``, half a pixel away from the PSF
  when a detector has an odd number of pixels. They now use the pixel
  ``n // 2``, where the focal plane puts the PSF. Detectors with an even number
  of pixels do not change.

- The PRF table cache gave the same key to configurations that build
  different tables: with an explicit ``size_x``/``size_y`` window the
  oversampling was left out, and a missing ``nzero`` (window as wide as the
  detector) was taken as ``nzero=4`` (window set by the dark rings). The second
  such channel built in a process took the first one's table. Only the
  analytic PSF was affected.
- ``size_x`` without ``size_y`` (or the reverse) failed with ``KeyError``; it
  is now refused with a ``ValueError`` that names the missing key.
- ``create_psf`` with a scalar wavelength returned the image transposed.
- ``RadiometricModel`` on a target list stopped at the second target with
  ``slim_output=True`` (pruning compacted, and so closed, the file inside the
  loop), and at the first with ``plot=True`` (``HDF5OutputGroup`` is not
  subscriptable). Its figures are now closed once saved.
- ``compact_hdf5_file`` (``_compact_hdf5_file`` before, still available)
  copies each dataset with the HDF5 library: datasets with no data no longer
  stop it, and arrays are not loaded whole into memory.
- Radiometric noise plot: a column with a unit that is not a noise unit was
  drawn with the values of the previous column; it is now left out.
- Channel bands in the focal-plane plots, and ``RadiometricPlotter``
  efficiency and apertures, now find the channels of a target-list file. Made
  from a table, the plotter says that these plots need the output file. Bands
  were drawn twice (darker than meant).

- The ``ndimage.convolve`` method of ``ApplyIntraPixelResponseFunction``
  wrapped around the edges: light near one edge of the focal plane reappeared
  on the opposite one. It now pads with zeros, as the other methods. This
  changes the results of the runs that use this (non default) method.
- ``create_psf`` with a shape other than ``airy`` or ``gauss`` failed with a
  ``NameError``; it raises ``ValueError``.
- ``irf_extent_pixels`` warns when the diffusion tails are cut at
  ``max_extent``, instead of cutting them silently.
- Radiometric noise plot: with ``contribs=False`` a table without the source
  or foreground photon noise no longer fails; a noise term that is zero
  everywhere is left out (it cannot be drawn on the log scale).
- The aperture figure of ``RadiometricPlotter`` includes the background stars,
  as the focal-plane figure does.
- Docstrings: the aperture functions are in ``exosim.utils.aperture``; the
  order and meaning of ``find_bin_aperture`` arguments; ``nzero`` is an
  integer; ``max_array_size`` gives an odd window one sample larger when even;
  the PRF table axes; the defaults of ``channel_edges`` and ``ch_lengend``.

- ``log_runtime_complete`` of the structured logger reported the time since the
  last ``log_runtime``, not since the logger was created. The recipes were not
  affected: they use the timer of ``TimedClass``.

- ``exosim.utils.psf``, ``exosim.utils.focal_plane_locations``,
  ``LoadPsfPaos`` and ``DownloadSed`` logged through the standard ``logging``
  module, so their information messages were lost and their warnings reached
  neither the ExoSim log file nor its format. They now use the ExoSim logger.

- ``SimulateObservation`` wrote its intermediate files as ``./test_common.h5``
  and ``./test_se.h5`` in the current folder, overwriting and then deleting any
  file with those names, and left them behind when a recipe failed. They now go
  to a temporary folder beside the output file, removed at the end in any case.

- ``ApplyAstronomicalSignal`` did not apply the last time step of the signal
  model, and a chunk of sub-exposures ending exactly where the model starts
  shifted the model by its own length, which with small chunks stopped the run
  with a shape error. Each sub-exposure covered by the model now receives its
  own column, whatever the chunk size. On the example this changes one
  sub-exposure per channel, the last one inside the model window. A model
  whose length does not match its timeline now raises a ``ValueError``.

- Arithmetic on a cached ``Signal`` (``cached=True``) wrote a dataset with a
  random name in the output file, holding the data of the operand, while the
  result itself stayed in memory in ``data``. The result is now an ordinary
  in-memory ``Signal``; to store it, use ``copy(cached=True, ...)``.
- ``Signal.copy(cached=False)`` on a cached signal returned a cached copy; the
  copy is now in memory, as asked.

- ``ApplyAstronomicalSignal`` convolved the signal model with the intrapixel
  response treating the samples beyond the detector as zeros, so in every
  sub-exposure inside the model window the target lost about 4.5% of its flux
  in the first and last pixel of each channel, also out of transit, and the
  transit depth there was wrong. The convolution is now normalised by the
  kernel weight on the detector (``convolve_intrapixel``). The other pixels are
  unchanged bit for bit. The loss was there from 2.2.5, when the pixel response
  started to extend over the neighbouring pixels: before, it covered one pixel
  only and no flux was lost.

- With an analytic PSF, ``psf/norm`` in the focal plane file was the PSF summed
  over time and wavelength (an image). It now holds the energy of each PSF, one
  value per time step and wavelength, as with a PSF from file. Nothing in ExoSim
  reads it.
- The example of ``RunConfig.apply_config_seed`` used an undefined variable.

- Time-dependent PSF: when a chunk holds a single sub-exposure, the
  astronomical signal uses the line shape of that time. It used the first one.
- ``CachedData`` and ``SetOutput`` no longer change the temporary folder of the
  whole Python process, which made parallel runs delete each other's files.
- MCP jobs still running are stopped when the server exits, also when the
  scientific libraries are imported late.
- The git branch and commit are found in a git worktree too.

- **The signals of channels with an analytic Airy PSF change by some tens of
  ppm.** The energy of the PSF inside its window came from an interpolated table,
  which was up to about 100 ppm too high for windows with half widths between 2
  and 30 :math:`F\lambda`, and stopped at 300 :math:`F\lambda`, where 6e-4 of the
  energy was missing. ``airy_rectangle_energy`` now computes an integral on the
  angle, with an error of about 1e-6 at most up to half widths of 1e4
  :math:`F\lambda`. In the example the total signal goes down by 33 ppm in the
  photometer and 35 ppm in the spectrometer, and the radiometric table changes by
  61 ppm at most. Gaussian PSFs and PSFs loaded from a file do not change.
- The table took about 1.7 s to build in every process, and is no longer needed.

- A cosmic ray with the ``cross`` shape on the first row or column of the
  detector also saturated a pixel on the opposite edge. The pixels of a shape
  that fall off the detector are now left out on every side, and are no longer
  listed in the ``saturated_pix`` column of the events table. Only simulations
  that give a probability to ``cross`` have different NDRs; the position, number
  and shape of the events do not change.

- Tests: the Python processes started by a test load the same copy of ExoSim as
  the test. In a git worktree they could load the installed one, so a test could
  fail on correct code or pass without checking the changes.

- ``rebin`` with NaN in a multidimensional array: the wrong samples were removed,
  so the NaN stayed and the other rows could change without a warning. Each row
  is now resampled without its own NaN, and gives the same result as alone. A row
  with fewer than two samples left is NaN. Inputs without NaN, and
  one-dimensional ones, give the same results as before.
- Tests: the MCP server tests put the logs back on stdout. They left them on
  stderr, and a logging test failed when it ran after them in the same process.

- **Documentation: the observing efficiency is set with**
  ``observation_efficiency``. The photon noise page called the keyword
  ``duty_cycle``, which the code does not read, so a configuration written from
  that page gets an efficiency of 1 and only a generic warning. If yours has
  ``duty_cycle``, rename it: the photon noise will change.
- Documentation: the examples of the instantaneous readout, of the reading scheme
  and of a custom responsivity use the current tasks and parameters. Wrong
  imports, command options, links and paths are corrected, and ``batman`` is no
  longer described as a package to install separately.
- Tests: a new test compares the examples, the commands, the XML keywords and the
  links of the documentation with the code.

Security
--------

- The lock file moves six dependencies past their published vulnerabilities:
  PyJWT 2.15.1, anyio 4.16.0, mcp 2.4.0, soupsieve 4.1.6, filelock 4.7.0 and
  opentelemetry-api 1.46.2. They come with the ``mcp`` and ``docs`` extras; the
  simulator itself does not use them.

- The lock file moves transformers to 5.27.1, past a published vulnerability of
  its ``serve`` command, which ExoSim does not use. It comes only with the
  ``mcp-embeddings`` extra.

.. _changelog-2.4.3:

[2.4.3_] - Transit threads, kTC seed and speed
==============================================

Added
-----

- ``write_table`` of the output groups takes ``column_groups`` (default
  ``True``). With ``False`` only the table is written, without the copy of each
  column in ``<table>_to_group``; the metadata then cannot be given, since they
  are written in that group. ArielRad, which removes those groups at the end of
  a run, saves the time of writing them.
- ``exosim.log.debug_enabled`` says whether debug messages can be printed with
  the current log level.

Changed
-------

These changes make runs faster without changing their results: on the ArielRad3
target list (128 targets, 32 workers), with ArielRad3's own changes, the run
goes from 133 s to 63 s, and the output file gives the same numbers.

- ``deposit_prf`` deposits a spectrum lying on one row, on an empty plane with
  one time step, with a new kernel that handles the rows in blocks, so that the
  innermost loop runs over contiguous memory. This is the case of the
  spectrometers, where the deposit took more than half of the time of a target;
  the new kernel is about five times faster and gives the same plane bit for
  bit. Any other deposit uses the kernel as before.
- ``AperturePhotometry`` sums each aperture with
  ``photutils.aperture.AperturePhotometry`` (photutils 3.1 or later) or with the
  aperture's ``do_photometry`` (older versions), instead of building the table
  of ``aperture_photometry`` for every spectral bin. The sums are the same, and
  the deprecation warnings of photutils 3.1 are gone.
- ``EstimatePlanetarySignal`` computes the wavelengths in separate processes
  when ``n_job`` is greater than 1. ``batman`` holds the GIL, so threads did not
  run at the same time and were slower than one: on the ExoSim example the
  sub-exposures took 292 s with 1 thread and 483 s with 8. With 8 processes
  they take 55 s, and the sub-exposures and the NDRs are the same as with 8
  threads (after the fix of the shared transit parameters).
- ``populate`` of ``ApplyAstronomicalSignal`` is compiled without
  ``parallel=True``: with no parallel loop in it, numba only split its short
  array operations among threads, and the function became slower as threads
  were added (about 2 s with 1 thread, 25 s with 8, 79 s with 32 on the ExoSim
  example).
- ``Signal`` normalises each unit once per process and keeps the result.
- ``check_units`` and ``PrepareInstantaneousReadOut`` format their debug
  messages, which can contain whole arrays, only when debug messages are
  printed.
- ``store_thing`` looks for strings only in text and object arrays.

Fixed
-----

- ``EstimatePlanetarySignal`` gives each wavelength its own copy of the
  ``batman`` parameters. The threads started with ``n_job`` greater than 1
  shared one object and wrote the radius and the limb darkening of their
  wavelength into it, so a light curve could be computed with the values of
  another wavelength. In a test with ``nonlinear`` limb darkening and a radius
  changing with wavelength, 22 of 64 wavelengths were wrong with 4 threads and
  the transit depth was off by up to about 1000 ppm, depending on how much the
  radius changes. We did not see it with ``quadratic`` limb darkening, but the
  code was the same. Light curves computed with one thread do not change; those
  computed with more threads since 2.0.0-dev17 (February 2025) should be made
  again if the planet radius or the limb darkening change with wavelength.
  Versions up to 2.0.0-rc2 computed one wavelength at a time and are not
  affected.
- ``AddKTC`` draws the offset of every ramp from ``RunConfig.random_generator``.
  The ramps starting inside a chunk took their offset from numba's own random
  generator, which the seed does not set, so two runs with the same seed gave
  different NDRs. Now they give the same NDRs. The statistics of the noise do
  not change, but its values do, so NDRs made with kTC noise are not
  reproduced bit by bit by this version.

.. _changelog-2.4.2:

[2.4.2_] - Smallest apertures
=============================

Changed
-------

- The user and developer documentation, the README and the test notes were
  rewritten in a plainer voice, closer to the original 2.0 documentation. The
  pages added since 2.3 (the PRF population, the comparison of the two
  populations, the PSF loaders and the MCP server) follow the same style.
  Code, configuration examples and equations are unchanged.

Fixed
-----

- ``find_rectangular_aperture`` and ``find_elliptical_aperture``, and with them
  the ``rectangular`` and ``elliptical`` modes of ``EstimateApertures``, return
  the smallest aperture that holds the encircled energy, as documented. They
  minimised only the distance from the energy asked for, which a long and thin
  aperture satisfies as well as a compact one, so the result depended on where
  the optimiser stopped and could be larger than the array. A tiny change of the
  focal plane could change the size, and the dark current and the read noise
  with it.
- ``find_rectangular_aperture`` returns its sizes as ``(h, w)``, as documented
  and as its callers read them. It returned ``(w, h)``, so ``EstimateApertures``
  and the crop of the time-dependent PAOS PSF swapped the spectral and the
  spatial side.
- ``find_bin_aperture`` compares with the energy of the whole column also when
  the array is taller than it is wide, and is solved with a root search. Each
  bin now aims at the ``EnE`` of the configuration: it used the energy reached
  in the bin before.
- The energy inside a rectangle is computed with exact pixel overlaps whatever
  the version of photutils. The ``exact`` method of photutils 2.3 is an
  approximation for rectangles, and moved the area by up to 0.4%.
- These functions raise a ``ValueError`` when the encircled energy is not
  between 0 and 1 or the image is empty.

  Aperture tables written with ``auto_mode`` ``rectangular`` or ``elliptical``
  should be regenerated.

.. _changelog-2.4.1:

[2.4.1_] - Dimensionless MULTIACCUM shot gain
=============================================

Fixed
-----

- ``Multiaccum`` returns a dimensionless shot-noise gain. It multiplied the
  photon variance by the exposure time :math:`(n-1)t_g` as well, so with
  ``tg`` in seconds the gain had units of time and its value depended on
  ``tg``: correlated double sampling gave a shot gain of ``tg`` instead of 1.
  The gain is now divided by :math:`(n-1)t_g`, as in ExoRad (CDS: read 2,
  shot 1). Results of configurations with a ``<multiaccum>`` section change;
  those without it do not.

.. _changelog-2.4.0:

[2.4.0_] - Curve sources and PSF reader hooks
=============================================

Added
-----

- ``LoadOpticalElementHDF5`` can read each curve of an element from its own
  source. ``<curve>_hdf5_file``, ``<curve>_group_key`` and
  ``<curve>_wavelength_key``, where ``<curve>`` is ``efficiency``,
  ``emissivity`` or ``radiance``, replace ``hdf5_file``, ``group_key`` and
  ``wavelength_key`` for that curve only. For example a mirror can take its
  reflectivity from its own group of the MPDB file and its emissivity from the
  group of another mirror (``emissivity_group_key``) or from another file.
  Configurations without these keys are read as before.

Changed
-------

- The process-level cache of PRF tables keeps up to 16 channels instead of 4,
  still within 1 GiB. A payload's channels are populated in the same order for
  every target, so with fewer entries than channels the least-recently-used
  cache evicted each table just before it was needed again and never hit: with
  Ariel's six channels every target rebuilt every table. On an ArielRad3 target
  list this takes the evaluation of 8 targets from 178 s to 120 s.
- ``CreateFocalPlane``, ``CreateFocalPlaneArray``, ``LoadPsfPaos`` and
  ``LoadPsfPaosTimeInterp`` no longer call ``gc.collect()`` after deleting
  their arrays. The arrays are freed as soon as they are deleted, since they
  are not in reference cycles, so the calls only cost time (about 0.1 s each,
  some seconds per target in a target list).
- The PRF deposit (``exosim.utils.prf._deposit``) is about 5.7 times faster.
  The 4 x 4 bicubic interpolation is now two passes of 4: the tables are
  interpolated along y once per row and wavelength node, and kept while the
  samples share the same y position and node, as every sample of a spectrum on
  a fixed row does; the x weights are computed once per sample instead of once
  per row. The result equals the direct sum up to the rounding of the
  reordered additions (at most 5e-16 of the plane's scale on Ariel's channels).
  On an ArielRad3 target this takes the deposit from 44.7 s to 7.9 s on one
  core. The x weights of a spectrometer take some tens of MB while the deposit
  runs.

- ``LoadPsfPaos`` reads its file through three methods, ``_psf_keys``,
  ``load_wl_sampled`` and ``_read_image``, kept apart from the resampling. A
  custom task that subclasses it and replaces these three reads PSFs written in
  another layout and keeps the flux-conserving resampling, the wavelength
  interpolation and the PRF population. ``_read_image`` receives the channel
  parameters, so such a task can take its options from the ``psf`` section.
  PAOS files are read as before.

Fixed
-----

- ``Signal.temporal_rebin`` now applies its ``fill_value`` (``"extrapolate"``
  by default) when it bins. Before, time steps beyond the data were set to 0,
  whatever ``fill_value`` was, so a time-dependent quantity rebinned onto a
  longer observation dropped to zero outside the times it was given for. The
  bins that reach beyond the data range now take the linear interpolation at
  their centre, with ``fill_value`` outside the range, and a warning gives the
  data range and the requested range.
- ``exosim.utils.binning.rebin`` placed the outer edges of the first and last
  bins half a spacing too close to their points, so those bins were half as
  wide as the others and their mean was shifted towards the inside of the grid.
  The end bins are now as wide as their neighbours and centred on their points
  (new helper ``exosim.utils.binning.bin_edges``). This changes, slightly, the
  first and last value of every binned rebin, spectral ones included.

- The log file given to ``configure_logging(log_file=...)`` or
  ``add_log_file`` now receives the log messages. structlog writes them
  straight to the console stream, so the ``logging.FileHandler`` added to the
  root logger never saw them and the file stayed empty (as with
  ``arielrad3 -l arielrad.log``). A last structlog processor now copies each
  rendered line to the open log files, without colour codes. The console
  logger still writes to stdout, so loggers can still be pickled and sent to
  worker processes. Records of other libraries reach the file through the
  standard handler, as before. ``add_log_file(reset=True)`` closes the files
  opened before.
  Configuring the same file again keeps one copy of each line and attaches
  the standard handler again. A log file that cannot be written (for example
  a full disk) is dropped instead of stopping the run.

- The HDF5 example in the optical path guide used ``task_model``
  ``LoadOpticalElement`` instead of ``LoadOpticalElementHDF5``.

.. _changelog-2.3.0:

[2.3.0_] - MCP server and PRF population
========================================

Added
-----

- ``exosim-mcp``: an optional Model Context Protocol (MCP) server that lets an
  MCP client (a desktop app, an IDE extension, an orchestrator) ask questions
  about ExoSim grounded in its documentation and source, validate and draft
  configurations, run pipelines as supervised background jobs and inspect the
  results. It is an access layer around the existing API and CLI and adds no
  scientific capability. Install it with ``pip install "exosim[mcp]"``; it needs
  the ``mcp`` SDK 2.x (``mcp>=2,<3``, the 1.x SDK is not supported). The guide
  is ``docs/source/user/mcp.rst``: per-client setup (Claude Desktop, Claude
  Code, VS Code, Cursor, opencode, Cline, Continue), troubleshooting, the safety
  model, verified example conversations and the known limits.
- 21 tools, 16 of them without execution: ``capabilities``,
  ``search_knowledge_base``, ``knowledge_base_manifest``,
  ``exosim_project_context``, ``customisation_guide``, ``validate_config``,
  ``compare_configs``, ``config_requirements``, ``draft_config``,
  ``list_pipelines``, ``describe_pipeline``, ``list_examples``,
  ``inspect_output``, ``explain_output``, ``suggest_next_steps`` and
  ``diagnose_error``; plus the execution tools ``run_pipeline``,
  ``get_job_status``, ``cancel_job``, ``list_jobs`` and ``plot_output``. Also
  the resources ``exosim://kb`` and ``exosim://kb/{+path}`` and the prompts
  ``new_simulation``, ``set_up_channel``, ``diagnose_failed_run`` and
  ``explain_output``. The pipelines are ``focalplane``, ``subexposures``,
  ``ndrs`` and ``radiometric``, discovered from the recipe classes.
- Self-contained install: the wheel ships the knowledge base, the example
  configurations and the reference configurations (142 files under
  ``exosim/mcp/_data``, 2.06 MB unpacked and 0.79 MB compressed), so no
  checkout is needed. The content root is ``--repo-root`` /
  ``EXOSIM_MCP_REPO_ROOT``, else the current directory or the installed
  checkout if it is an ExoSim checkout, else the packaged content;
  ``capabilities()`` reports which and warns when the knowledge base is empty.
- Grounded answers: ``search_knowledge_base`` ranks structure-aware chunks with
  BM25 and returns ``status="insufficient_evidence"`` when nothing matches. The
  search is lexical, so an off-topic question that shares ordinary words with
  the documentation can still return ``ok``. Optional hybrid retrieval with
  sentence embeddings needs ``pip install "exosim[mcp,mcp-embeddings]"`` (the
  extra does not include ``mcp`` and pulls in PyTorch) and
  ``EXOSIM_MCP_RETRIEVAL=hybrid``. ``nox -s retrieval-eval`` guards the ranking.
- Safety summary: the sandbox confines the paths the tools accept to the
  content root (read), the working directory (``--work-dir``, all writes) and
  ``EXOSIM_MCP_ALLOW_DIRS``. With execution enabled, which is the default, a
  client that can write a configuration and run it can execute arbitrary code
  through the Python tasks a configuration references: the sandbox does not
  confine what a run does. ``exosim-mcp --no-exec`` (``EXOSIM_MCP_NO_EXEC``)
  removes the five execution tools. Runs are separate processes, limited by
  ``EXOSIM_MCP_MAX_RUNTIME`` (default 3600 s), ``EXOSIM_MCP_MAX_JOBS`` (default
  2, beyond which ``run_pipeline`` returns ``status="refused"``) and
  ``EXOSIM_MCP_MAX_THREADS``, and are terminated when the server exits. The
  default transport is stdio; ``--transport http|sse`` listens on
  ``127.0.0.1:8000`` by default and has no authentication, so do not expose it
  on an untrusted network. Two runs never write the same output (a second
  ``run_pipeline`` on a running job's output is refused), ``wait_seconds`` is
  capped at 50 s so a call stays below client tool timeouts, and a work
  directory that cannot be created falls back to ``~/.exosim/mcp-runs`` with a
  warning (an explicit one that cannot be used is a clear error).
- Tool errors reach the client with their message
  (``Error executing tool X: <message>``), and ExoSim's console logs go to
  stderr so that they never corrupt the stdio protocol stream. Job logs hold
  everything a run printed, without colour codes.
- ``AGENTS.md`` and the guides under ``docs/ai-agents/`` for AI coding
  assistants, checked by ``nox -s check-agent-docs``, and a "Common
  configuration edits" user guide page.

- Pixel response function (PRF) population of the focal plane, selected with
  ``<psf><population>prf</population></psf>`` (it is the default, see the
  ``prf-default`` entry; ``<population>sampled</population>`` gives the
  previous population, unchanged bit by bit). Instead of adding
  point-sampled monochromatic PSFs and convolving the oversampled plane with
  the intra pixel response (the IRF), the signal of a pixel centred at
  :math:`r_p` from a source at :math:`r_s` is computed as
  :math:`\int PSF(r - r_s) P(r - r_p) d^2 r`, with :math:`P` the extended
  Barron et al. (2007) response (diffusion length, inter-pixel gap and
  neighbouring pixels as in the IRF). The PSF is tabulated on a fine grid
  (``<prf_sampling>``, default 10 samples per pixel), convolved with the
  response with a third order quadrature, and deposited for every sample of
  the source spectrum, on the wavelength grid of the source (the source is
  *not* rescaled onto the focal plane columns), at its exact position: the
  continuous wavelength solution for the spectrometers, the physical pixel
  ``N // 2`` for the photometers (where the apertures are centred) and the
  unrounded pointing offset. The signal does not
  depend on the oversampling factor (``osf = 1`` gives the physical pixels
  exactly, a larger factor is only needed to jitter the plane), the pixel
  integration and the charge diffusion are exact up to the tabulation (against
  a brute-force integration of PSF x pixel response: 0.02-0.06% per pixel for
  ``F*lambda/d = 2.5``; for the undersampled ``F*lambda/d = 0.73`` 0.2-0.3%
  for the pixels above 0.1% of the peak with ``prf_sampling = 20`` and 0.7% with
  the default 10, always below 0.05% of the peak), and the flux is the source
  flux times the energy inside the PSF
  window (by default a square as large as the shorter side of the detector, odd
  and centred, as for the sampled population; ``nzero`` or ``size_x`` and
  ``size_y`` override it, and the light outside the window is lost). The PSF is the analytic Airy or Gauss one (tabulated at
  ``<prf_nodes>`` wavelengths, default 24) or the PAOS one (resampled on the fine
  grid from the PAOS wavelengths, flux exact). Every sub-pixel of the plane holds
  the signal of a pixel centred on it, as after the IRF, hence the readers
  (decimation ``[osf // 2 :: osf]``, saturation, apertures, jitter) are
  unchanged; the plane is flagged with
  ``metadata["pixel_response_applied"] = True`` and ``apply_irf`` /
  ``apply_irf_to`` / ``ApplyIntraPixelResponseFunction`` leave it untouched.
  A custom ``irf_task`` (it cannot be folded into the analytic response), time
  dependent PSFs and custom PSF tasks are refused with a clear error. The
  oversampling of a channel with the PRF population does not require an
  ``irf_task``.

  New API: ``Channel.populate_source_planes(pointing)`` (the right sequence of
  steps for both populations, now used by ``CreateFocalPlane.run_channel``),
  ``Channel.populate_focal_plane_prf`` and
  ``Channel.populate_bkg_focal_plane_prf`` (for wrappers),
  ``exosim.tasks.instrument.PopulateFocalPlanePrf``, ``exosim.utils.prf``,
  ``LoadPsfPaos.load_fine_psf`` and ``ComputeSourcesPointingOffset(...,
  exact=True)``, which returns the offsets in sub-pixels as floats (the
  rounded values remain the default).

- The PRF population is independent of the oversampling also for a real
  wavelength solution: the wavelength nodes of the tables, the size of the PSF
  window when it is set with ``nzero`` (proportional to the longest wavelength
  and rounded to a number of fine cells) and the part of the source spectrum that falls on the focal plane are
  defined on the *physical* pixels (the wavelengths of their outer edges,
  ``exosim.utils.prf.physical_axis_edges``; the range of the axis for a
  photometer), not on the centres of the first and last sub-pixels, which depend
  on the oversampling. Before, for a spectrometer with an Airy PSF
  (``F*lambda/d = 2.5``) and a spectrum starting at 1 um, the window of
  ``osf = 3`` and ``5`` was one fine cell larger than for ``osf = 1`` and the
  signal differed by up to 0.8% above 5% of the peak; now the three agree
  within 1e-4 of the peak.

- The shape of the PAOS PSFs resampled on the fine grid of the PRF tables is
  now the cubic (bicubic spline) interpolation of the PAOS intensity instead of
  the bilinear one, with the negative values (ringing) clipped to zero; the
  image is then rescaled to the exact energy of the window, as before. For an
  analytic Gaussian of 0.56 pixel sigma written in PAOS format, the bilinear
  interpolation flattened the fine image by 2% (PAOS cell of 2.5 um) to 12%
  (6.9 um) per fine cell above 10% of the peak; the cubic one is within 0.7%
  (0.3% on the peak).

- The PRF tables depend only on the PSF configuration of the channel (the PSF
  file or the analytic parameters, F-numbers, pixel size, diffusion length,
  inter-pixel gap, ``prf_sampling``, ``prf_nodes`` and the window),
  not on the source, the target or the time: they are kept in a process-level
  cache (``exosim.utils.prf.cached_tables``, keyed by a hash of exactly those
  inputs, the last 4 channels and at most 1 GiB), so that populating several
  targets or time steps with the same channel builds them once (AIRS-CH0 of
  Ariel: 0.9 s for the first target, 0 s for the following ones, out of
  1.2 s and 0.3 s). ``<psf><prf_cache>False</prf_cache></psf>`` disables it.
  Every worker process of a joblib or multiprocessing pool has its own cache.
  New helpers: ``clear_prf_cache`` and ``prf_cache_info``.

- For PAOS PSFs the PRF tables get extra wavelength nodes (at most 5% apart)
  beyond the PAOS wavelengths, up to the edges of the band, each one the edge
  PSF scaled in size with the wavelength as in the sampled population; the band
  edges are part of the cache key also for PAOS PSFs.

- The PRF population stores the point-sampled PSF cube in the ``psf`` group of
  the focal plane file (``psf_cube``, ``norm`` and ``wavelength``), as the
  sampled population does. The sub-exposures read the instrument line shapes
  from it (``LoadILS``), so ``CreateSubExposures`` with an astronomical signal
  now works with the PRF population.

- ``exosim.utils.prf.prf_unsupported_reason`` returns why the PRF population
  cannot be used for a channel configuration (``None`` if it can).

Changed
-------

- ``setuptools`` is now a runtime dependency (``batman`` needs ``distutils`` on
  Python 3.12). Nothing else in the ExoSim library, its CLI or its configuration
  format changes: the MCP server is only loaded by ``exosim-mcp``.

- The pixel response function (PRF) population is now the default focal plane
  population. Without ``<psf><population>`` in the channel, the focal plane is
  populated with the exact pixel integral of the PSF instead of point-sampled
  PSFs followed by the IRF, and the result no longer depends on the
  oversampling factor. ``<population>sampled</population>`` selects the old
  scheme. The radiometric model (``RadiometricModel.populate_source_focal_plane``)
  follows the population of the channel too. **This changes the absolute
  signals.** For undersampled PSFs the brightest pixel, and with it the
  saturation time and the frame time, changes by up to a few per cent with
  respect to the sampled population, while the signal in the aperture changes
  by much less.
- If ``<psf><population>`` is absent and the configuration is one the PRF
  cannot reproduce, ExoSim falls back to the sampled population and logs a
  warning, once per channel, with the reason. The unsupported configurations
  are a custom ``irf_task``, a time-dependent PSF or a ``psf_task`` other than
  ``LoadPsfPaos``, and a detector without ``delta_pix``. Add
  ``<population>sampled</population>`` to silence the warning. An explicit
  ``<population>prf</population>`` on such a configuration still raises an
  error.

Removed
-------

- ``safety`` from the ``dev`` extra: it pinned ``filelock<4`` (no patched
  release possible) and pulled in Authlib, joserfc and nltk. It was not run by
  ``nox`` or CI; dependency advisories come from GitHub Dependabot.

Fixed
-----

- cosmic-ray event distribution across sub-exposures now draws from
  ``RunConfig.random_generator`` instead of the global NumPy RNG, so a run with
  a fixed ``random_seed`` reproduces the same cosmic-ray placement; this also
  removes an order-dependent flake in the detector test suite

- ``EstimatePlanetarySignal`` no longer produces NaN limb darkening
  coefficients or planet radii when the requested wavelength grid extends beyond
  the table (for example the example spectrometer, which reaches 3.72 um, with
  a table ending at 3.499 um). The NaN propagated to the signal model, to the
  sub-exposures and, in ``exosim-ndrs``, to a misleading numpy ``lam value too
  large`` error. Values outside the table are now linearly extrapolated, empty
  bins inside it are linearly interpolated, and a warning gives the file, the
  table range and the requested range.
- ``AddShotNoise`` raises a ``ValueError`` that names the dataset and counts
  the non-finite values, instead of numpy's ``lam value too large``.
- The documentation of ``exosim.utils.binning.rebin`` now states that, when it
  bins, empty bins (including output points beyond the data) are NaN and
  ``fill_value`` is used by the interpolation path only. The behaviour is
  unchanged.

Security
--------

- ``uv.lock`` refreshed to patched releases flagged by GitHub security
  advisories: Pillow 13.0.0, certifi 2026.10.23, filelock 4.2.10, tornado
  6.6.1, urllib3 2.8.0, virtualenv 21.15.6, setuptools 84.2.1, jupyterlab
  4.6.6, notebook 7.6.5 and nbconvert 7.17.2. The lock is what ``uv sync``,
  CI and development environments install; the requirements declared by the
  package are unchanged, so a ``pip install`` already resolves to current
  releases.

.. _changelog-2.2.5:

[2.2.5_] - Focal-plane fixes
============================

Added
-----

- ``Channel.apply_irf_to(focal_plane)`` applies the intra pixel response
  function to an arbitrary focal plane; ``Channel.apply_irf()`` uses it for the
  focal plane and the background focal plane.

Fixed
-----

- Radiometric target-list mode no longer forces an oversampling of 1 by
  default. With ``osf = 1`` the PSF is point-sampled at the pixel centres and
  not integrated over the pixel, so the brightest pixel of an undersampled PSF
  was overestimated (about 30% for an FGS-like Airy PSF). The payload
  oversampling is now kept and the intra pixel response function is applied, as
  in the full simulator.
- ``locate_wavelength_windows`` placed the PSF centre on an edge sub-pixel when
  ``osf > 1`` (photometer axes and spectrometer spatial axis without spatial
  wavelength solution), so the source sat ``(osf // 2) / osf`` pixel off the
  centre of the physical pixel read by the decimation ``[osf // 2 :: osf]``.
  The PSF is now centred on the centre sub-pixel of the same physical pixel
  used with ``osf = 1``, independently of the oversampling. Results for
  ``osf = 1`` are unchanged.
- The intra pixel response function kernel
  (``CreateIntrapixelResponseFunction``, and
  ``CreateOversampledIntrapixelResponseFunction``) was sampled only inside the
  pixel and then renormalised to ``osf**2``. With a non-zero diffusion length
  the Barron et al. (2007) response has tails outside the pixel (about 11% of
  the 1D response for 18 um pixels and 1.7 um diffusion length): the charge
  diffusing into the neighbours was put back into the pixel, so the signal of a
  centred star was overestimated (about +3% for ``F*lambda/d = 2.5`` and
  +19-20% for ``F*lambda/d = 0.73``, not converging with the oversampling). The
  kernel now covers the pixel and as many neighbours as needed (response below
  1e-6 of the peak, ``K = 0`` without diffusion), the inter-pixel gap is zeroed
  around every pixel boundary, and it is still normalised to sum ``osf**2``
  (flat field flux is conserved). The central pixel now agrees with a direct
  integration of the PSF times the pixel response within 1% at ``osf = 7``.
  ``ApplyAstronomicalSignal`` decimates the model by the oversampling factor
  rather than by the kernel size. **This changes the output of the full
  focal-plane simulator (every focal plane, hence every simulated image and
  light curve of a channel using the IRF with diffusion), not only the
  radiometric model.** Results with ``diffusion_length = 0`` are unchanged.
- ``LoadPsfPaos.load_imac`` (and ``LoadPsfPaosTimeInterp``) aligned the PAOS PSF
  centre with the sample ``size * osf // 2`` of an array of ``size * osf - 1``
  samples, while the focal plane population and
  ``locate_wavelength_windows`` take ``shape // 2`` as the PSF centre. With an
  even ``size * osf`` the PSF was therefore placed one sample off on both axes:
  one full pixel with ``osf = 1`` and ``1/osf`` pixel otherwise (the AIRS-CH0
  spectrum of the Ariel payload was shifted by one column at ``osf = 1``).
  The PSF is now aligned at the index actually used as its centre. **This
  changes the output of the full focal-plane simulator (position of every PAOS
  PSF on the focal plane), not only the radiometric model.**
- The wavelength (and spatial) axes of the focal plane were anchored on the
  first sub-pixel (``x_j = j * delta / osf``), while physical pixel ``m`` is
  read on sub-pixel ``osf * m + osf // 2``: the spectrum was shifted by
  ``(osf // 2) / osf`` pixel with respect to ``osf = 1`` and the wavelength of
  a physical pixel depended on the oversampling. The axes are now
  ``x_j = (j - osf // 2) * delta / osf``, so the wavelength read at physical
  pixel ``m`` is the same for every ``osf``. Results for ``osf = 1`` (and for
  ``center: auto`` with odd ``osf``) are unchanged. **This changes the
  wavelength axis of the full focal-plane simulator for ``osf > 1``.**
- ``InstantaneousReadOut`` (no-jitter branch) and ``AddForegrounds``
  decimated the oversampled focal plane with ``[::osf]``, while every other
  reader uses ``[osf // 2 :: osf]``. The sub-exposures were therefore read
  ``(osf // 2) / osf`` pixel off. Both now use ``[osf // 2 :: osf]``. The jitter
  branch already sampled the plane centred on ``osf // 2`` and is unchanged.
- ``InstantaneousReadOut`` converted the pointing jitter to sub-pixels with
  ``astype(int)`` (truncation toward zero), which shrank the jitter amplitude
  (rms of the brightest-pixel series 7-12% too low). The offsets are now
  rounded to the nearest sub-pixel (``floor(x + 0.5)``, symmetric in sign, no
  bias). **This changes the jittered sub-exposures.**
- The wavelength widths used to turn the spectral densities of the sources
  and of the path radiances into signals per focal-plane column
  (``Channel.rescale_sources`` / ``rescale_radiances``) gave a full step to the
  two end samples of a photometer axis, although the axis runs from the first
  to the last wavelength of the band, the two ends included. The band was
  widened by one step, hence the photometer signal was too high by about
  ``3.2% / osf`` (+2.1% at ``osf = 1`` and +0.3% at ``osf = 7`` for the example
  photometer, against the independent integral of the spectrum over the band).
  The end samples now weigh half a step (trapezoid rule): the signal agrees
  with the integral within 0.04% at any oversampling. Spectrometers are
  unchanged. **This lowers the photometer signal and background by a few
  per cent at small oversampling.**

- **The absolute signals of the focal-plane simulator change** (every focal
  plane, hence every simulated image and light curve, and the radiometric
  model built on it): PSFs truncated to a finite window were normalised to
  unit sum *inside* the window, so the energy falling outside it was put back
  into the core.

  - ``create_psf`` (analytic Airy and Gauss PSFs) now sets the sum of each PSF
    to the fraction of the *total* analytic energy that falls inside the
    window (the shape is the sampled profile, rescaled). The fraction is
    computed analytically and does not use the samples, so it is independent
    of the sampling (also for undersampled PSFs, ``F wl < delta``, where the
    sum of the point samples differs from the integral): exact
    ``erf(wx/(sqrt(2) sx)) erf(wy/(sqrt(2) sy))`` for the Gaussian, and for the
    Airy pattern a lazily built table of the energy inside a rectangle,
    interpolated in ``log(u), log(v)`` (``u, v`` the window half widths in
    ``F wl``). With the default ``nzero = 4`` the Airy window holds 91-97% of
    the energy, hence every pixel and aperture received 3-9% too much light
    (3.5-5.5% in fixed apertures of the Ariel channels). The fraction of
    energy outside the window is logged per channel (INFO), with a WARNING
    above 1% suggesting a larger ``nzero``.
  - ``LoadPsfPaos.load_imac`` (and ``LoadPsfPaosTimeInterp``) rebin the PAOS
    PSF with an exact flux-conserving separable overlap of the PAOS cells with
    the sub-pixels (each PAOS sample is the integral over its own cell), so
    the window holds its true share of the PAOS volume at any oversampling,
    instead of the volume of the whole PAOS array. Each sub-pixel holds the
    flux in its cell (the IRF box sum then gives exact pixel integrals). The
    subtraction of the minimum of the window is removed, the PSF is zero
    outside the PAOS array, and ``LoadPsfPaosTimeInterp`` does not
    renormalise the cube after cropping it. For the Ariel PAOS files the
    window holds 99.0-100% of the PAOS energy at ``osf = 1`` and ``3``.

- PAOS PSFs outside the wavelengths of the PAOS file. A channel can have light
  at wavelengths where the PAOS file has no PSF (for instance a photometer with
  a red leak in its efficiency: the Ariel FGS-VISPhot has PSFs from 0.40 to
  0.70 um and light up to 2 um). The PSF images were extrapolated linearly,
  which gives negative, unphysical images (at 1.5 to 2 um the negative energy
  was two to three times the total energy): with a 3330 K star the brightest
  pixel of VISPhot was 10% too low and did not converge with the oversampling.
  Now, inside the PAOS range the images are interpolated linearly as before,
  and outside it the PSF of the nearest PAOS wavelength is scaled in size in
  proportion to the wavelength, conserving its energy
  (``exosim.utils.psf.scale_psf_image``). This is exact for the diffraction
  pattern and keeps the aberrations of the edge wavelength.
  ``LoadPsfPaosTimeInterp`` is fixed too. A PAOS file with a single wavelength
  is now the edge PSF scaled at every other wavelength, instead of a constant
  PSF.

- A channel with an ``<oversampling>`` in its ``<detector>`` but no
  ``<irf_task>`` ran silently at an oversampling of 1:
  ``CreateFocalPlaneArray`` set it to 1 with only a warning, and the
  recipes (``CreateFocalPlane``, ``RadiometricModel``) applied the intra pixel
  response function (IRF) only if ``irf_task`` was present. The PSF was then
  sampled at the pixel centres and not integrated over the pixel, so the
  brightest pixel of an undersampled Airy PSF was 18-29% too high. A pixel
  always integrates the light over its area, so the configured oversampling is
  now always kept and, whenever it is larger than 1, the IRF is applied with the
  default task, ``CreateIntrapixelResponseFunction``, if ``irf_task`` is not
  given. Without ``diffusion_length`` the default kernel is a top-hat over the
  pixel (``osf x osf`` equal values, summing to ``osf**2``). There is no switch
  to restore the old behaviour: use an earlier release. **This changes the
  results for payloads that set an oversampling without ``irf_task``: the focal
  planes, the signals and the saturation times of every such channel.**

- **The absolute signals of channels with an analytic (Airy or Gauss) PSF
  change.** Two faults of the PSF window are fixed. There is no switch to
  restore the old behaviour: use an earlier release.

  - ``create_psf``: the window was half as wide as documented. Its half width
    was :math:`j_{1,n} F\lambda / (2\pi)`, but the Airy pattern of the code,
    :math:`J_1(\pi r / F\lambda)`, has its n-th dark ring at
    :math:`j_{1,n} F\lambda / \pi`. With the default ``nzero = 4`` the window
    reached :math:`2.1 F\lambda` and held 91% of the light, not
    the fourth dark ring at :math:`4.2 F\lambda`. The half width is now
    :math:`j_{1,n} F\lambda / \pi`, so ``nzero`` is the number of dark rings
    that the window reaches. The Gaussian PSF uses the same window and it is
    also twice as wide. **A configuration with an explicit ``nzero`` gets a
    window twice as wide, and more light.**
  - ``PopulateFocalPlane``: the default window lost light that lands on the
    detector. Without ``nzero`` and ``size_x``/``size_y`` in ``<psf>``, the
    window is now a square whose side is the shorter side of the oversampled
    focal plane (made odd and centred, never larger than the focal plane), the
    rule that ``LoadPsfPaos`` already uses. The light lost is now only the
    light that falls outside the detector square, computed by the same
    analytic energy fraction. An explicit ``nzero`` or ``size_x``/``size_y`` is
    respected. ``size_x`` and ``size_y`` were also ignored unless a ``size``
    key was present; they are now read as documented.

  On the Ariel payload (1 h, oversampling 3), the NIRSpec total star signal
  rises by 2.6% (7.705e6 to 7.902e6 in the sum of the decimated focal plane)
  and the brightest pixel holds 1.145% of it instead of 1.174%. The PSF cube of
  a channel grows from the old default window to the detector square (NIRSpec:
  47 x 71 to 179 x 179 sub-pixels), and with it the memory of the PSF cube and
  the run time of the population step. Channels with a PAOS PSF are unchanged.

- The source of a `photometer` was placed on physical pixel ``N // 2 - 1``, one
  pixel below and to the left of the pixel ``N // 2`` on which every aperture
  is centred (``EstimateApertures`` and ``find_elliptical_aperture`` use
  ``shape / 2``, which in the :mod:`photutils` convention is the centre of pixel
  ``N // 2``; the aperture files of the Ariel payload do the same). The offset
  dates back to the first version of the code and most likely compensated the
  PAOS PSF being one sample off, fixed earlier in this release: with both, the
  star sat on pixel ``N // 2`` at ``osf = 1``. After that fix the offset moved
  the star one pixel away from the aperture centre, and the star signal in the
  aperture of the photometers was 2.5 to 4.5% too low (toy payload of the
  ArielRad2 comparison). The source of a photometer is now on pixel
  ``N // 2``, as for the spectrometers. **This changes the star signal in the
  aperture and the brightest pixel of the photometers.**

- The jitter magnification grid of ``InstantaneousReadOut.oversample`` did not
  keep the centre of the pixels fixed. The centre of the physical pixel ``m``
  is the sub-pixel ``osf * m + osf // 2`` of the focal plane, and
  ``o * m + o // 2`` after the magnification ``mag``, with ``o = osf * mag``.
  The old grid placed the new sub-pixels at ``-(mag - 1) / (2 * mag)`` from the
  old ones, which matches the pixel centres only when ``osf`` and ``mag`` are
  both odd. In the other cases the jittered scene was shifted by a fraction of
  an old sub-pixel (for ``osf = 3`` and ``mag = 4``, about 0.04 pixels). The new
  sub-pixel ``n`` now samples the old focal plane at
  ``osf // 2 + (n - o // 2) / mag``, so that the centres coincide for any
  ``osf`` and ``mag``. ``get_oversample_factors`` and ``oversample`` take the
  base oversampling factor ``osf`` as a new required argument. For odd ``osf``
  and odd ``mag`` the result is unchanged. **This changes the position of the
  jittered scene when ``osf`` or ``mag`` is even.**
- ``force_power_conservation`` divided the power of the original focal plane by
  the square of the magnified oversampling factor ``osf * mag`` instead of
  ``osf``, so the target power was wrong by a factor ``mag**2`` whenever the
  jitter magnification was larger than one. It now uses the base oversampling
  factor. **This changes the signal of the jittered channels when
  ``force_power_conservation`` is enabled and the magnification is above one.**

.. _changelog-2.2.4:

[2.2.4_] - Rescale sources API
==============================

Added
-----

- ``Channel.rescale_sources()`` and ``Channel.rescale_radiances()``: the two
  halves of ``Channel.rescale_contributions()``, which now calls both and
  behaves as before. A pipeline that propagates the sources a second time
  (for example after ``define_sources``) can rescale only the sources, without
  multiplying the path radiances by the wavelength step again.

.. _changelog-2.2.3:

[2.2.3_] - Elliptical aperture area
===================================

Fixed
-----

- elliptical apertures: ``aperture_size`` (the pixel count used by
  ``ComputeConstantDarkCurrentNoise`` and ``ComputeConstantReadNoise``) was
  computed as :math:`\pi (a/2)(b/2)`, four times smaller than the area
  integrated by the photometry, which uses ``a`` and ``b`` as the semi-axes of
  the ``photutils`` ``EllipticalAperture``. It is now :math:`\pi a b`.
  ``find_elliptical_aperture`` likewise returns :math:`\pi a b` as its area
  (it returned ``a * b``) and its docstring now states that the sizes are
  semi-axes. Aperture tables generated with earlier versions have a wrong
  ``aperture_size`` for elliptical rows and should be regenerated

.. _changelog-2.2.2:

[2.2.2_] - Fix ACES solar-metallicity SED download
==================================================

Changed
-------

- the documentation home page now points readers who only need signal and
  noise budgets to ExoRad 2, the radiometric model ExoSim 2 builds on

Fixed
-----

- ``DownloadSed`` with ``model_name="phoenix-aces"`` built a 404 URL for a
  solar-metallicity star: the Goettingen server names the directory and files
  ``Z-0.0`` / ``lte...-0.0...``, but the URL builder formatted ``0.0`` as
  ``+0.0``. Metallicity formatting is now routed through ``_feh_str``.

.. _changelog-2.2.1:

[2.2.1_] - Pipeline hardening
=============================

Changed
-------

- user guide and developer guide reworked for clarity: tighter prose, corrected
  grammar, consistent sentence-case headings, and each mechanism now explains
  the reason behind it, not just the behaviour
- home page, user-guide and developer-guide landing pages now share the same
  card-based navigation with consistent line icons, rendered from
  reStructuredText instead of hand-written HTML and clip-art

Removed
-------

- unused documentation dependencies from the ``docs`` extra
  (``sphinx-rtd-theme``, ``sphinx-panels``, ``sphinxcontrib-napoleon``,
  ``nbsphinx``, ``myst-parser`` and a few transitive-only pins)

- dead duplicate ``PrepareInstantaneousReadOut.force_power_conservation`` method
  (the live implementation is in ``InstantaneousReadOut``)

Fixed
-----

- ``nox -s docs`` and ``nox -s docs-live`` now install the ``docs`` extra, so the
  documentation builds on a clean checkout (Sphinx and the theme were missing)
- two broken links on the user-guide landing page
- several ``note`` and ``warning`` admonitions that were not rendering because
  their content was not indented
- broken cross-references to the installation instructions from the quick-start
  and FAQ pages
- malformed XML in the custom-task example (``unit`` attributes now quoted) and a
  duplicate documentation label for pixel non-linearity
- stale continuous-integration details in the contributing guide (workflow name
  and supported Python versions)
- title overline/underline mismatch on the sky-sources page that newer Sphinx
  rejects
- corrupted LaTeX in several task docstrings (``\frac``, ``\times`` and similar
  were being read as escape characters), so the rendered formulae for read
  noise, dark current noise and the dark-current map are now correct
- the ExoSim logo no longer overflows and clips the page header

- ``FocalPlanePlotter`` failed with ``KeyError: 'channels'`` on a normal
  focal-plane output: it looked for ``channels/channels`` instead of
  ``channels``

- ``exosim.__branch__`` and ``exosim.__commit__`` were always ``None``: the git
  metadata reader looked for ``.git`` one directory too shallow

- ``InstantaneousReadOut`` in memory-saving mode (``slicing=True``) crashed with
  ``AttributeError: 'InstantaneousReadOut' object has no attribute
  'getOversampleFactors'`` whenever the pointing jitter needed sub-pixel
  magnification; the call now uses the renamed ``get_oversample_factors``

- the target-list mode of ``RadiometricModel`` (a ``targetlist_filepath`` under
  ``sky/source``) crashed with ``KeyError: component not found``: it rebinned
  the channel efficiencies from the file root instead of from the per-target
  ``targets/<name>/channels`` group. The recipe now runs to completion and
  writes a radiometric table for every target in the list.

- ``RadiometricModel`` and ``CreateFocalPlane`` failed on a payload with a
  single, unwrapped ``channel`` entry (``KeyError: component not found`` /
  ``KeyError: 'Photometer'``): the efficiency-rebinning and the
  foreground/source signal helpers iterated the channel dictionary as if it
  were the multi-channel mapping. Single-channel configurations now run through
  the whole radiometric pipeline.

- ``Signal.get_slice`` / ``Signal.set_slice`` now accept a plain ``float``
  start/end time as documented (assumed to be hours); before they raised
  ``AttributeError``
- ``AddGainDrift`` raises a clear ``KeyError`` when neither
  ``gain_drift_amplitude`` nor the amplitude range is configured, instead of an
  ``UnboundLocalError``
- ``EstimatePlanetarySignal`` raises a clear ``ValueError`` when the planet
  ``rp`` is neither a file path nor a number, instead of an
  ``UnboundLocalError``
- ``Channel.target_source`` raises an informative ``KeyError`` when several
  sources are defined but none (or more than one) is flagged as the science
  target, instead of an ``IndexError``
- ``RadiometricModel`` now passes the per-channel configuration to the
  sub-foreground signal task, so the ``<contribution>_total_signal`` columns are
  computed for every channel type
- ``CreateFocalPlane`` infers the wavelength grid from the channel passbands
  (``channel``/``wl_min``/``wl_max``) when ``wl_grid`` is absent from the
  configuration; the previous fallback looked up a non-existent ``channels`` key
  and always used the 1-2 micron default
- the spectrometer focal-plane builder no longer relies on a fragile
  buffer-level ``array == zeros`` comparison to detect a flat wavelength axis
  (in ``CreateFocalPlaneArray._wav_osr`` and the PSF window locator); it now
  checks the values explicitly
- ``locate_wavelength_windows`` raises a clear error for an unsupported PSF
  dimensionality or channel type instead of returning ``None`` (which made the
  caller fail with an opaque unpacking ``TypeError``)
- ``EstimateZodi`` no longer loops forever when the bundled ``data`` directory
  cannot be found by walking up from the module; the search is bounded and
  raises ``OSError`` if it fails
- ``AccumulateSubExposures`` corrupted the ramp of a single-exposure
  acquisition: the first chunk read ``state_machine[-1]`` / ``dataset[-1]`` (the
  wrapped-around last frame) as its carry-in offset. The first chunk now starts
  from zero
- ``AnalogToDigital`` clips the converted signal to the ADC full scale; a bright
  pixel above full scale with a fixed ADC gain used to wrap around on the
  integer cast (e.g. 200000 counts became 3392 on a 16-bit ADC)
- ``AddCosmicRays`` no longer fails with an ``UnboundLocalError`` when the
  configured ``interaction_shapes`` probabilities sum to less than one; the
  event shape falls back to the last configured shape
- ``MergeGroups`` raises a clear error when the number of sub-exposures is not
  ``n_groups * n_ndrs`` instead of silently mis-averaging a truncated group or
  raising ``IndexError``
- ``ComputeSourcesPointingOffset`` computes the source-to-pointing offset with
  ``SkyCoord.spherical_offsets_to``, so it handles the RA 0/360 wrap and the
  ``cos(dec)`` foreshortening (a plain RA/Dec difference was wrong away from the
  equator and near RA = 0); the offset is now rounded to the nearest sub-pixel
  rather than truncated

Security
--------

- refreshed the locked dependency versions to pull in security fixes for
  ``pillow``, ``requests``, ``urllib3``, ``cryptography``, ``idna``,
  ``jupyter-server``, ``jupyterlab``, ``notebook``, ``nbconvert``, ``mistune``,
  ``tornado``, ``pygments`` and the ``safety`` toolchain (``authlib``,
  ``nltk``); this clears the outstanding Dependabot alerts on ``uv.lock``. The
  release still installs the highest compatible versions for end users, so this
  only affects reproducible development and CI environments

.. _changelog-2.2.0:

[2.2.0_] - End-to-end simulations
=================================

Added
-----

- new recipe ``SimulateObservation`` to run the full simulation pipeline from an options file to the NDRs
- radiometric model now supports target-list mode
- new documentation section for the radiometric model with a detailed description of the pipeline and operating modes
- observation efficiency can now be specified in the options file
- ``slim_output`` option for recipes to reduce output file size by dropping intermediate data products
- SED download task to fetch stellar spectra from online databases (currently Phoenix models only)

Changed
-------

- ``fast_convolution`` now uses ``scipy.signal.fftconvolve`` for better performance and accuracy
- saturation time now includes the well-depth fraction; integration time is the minimum saturation time across the detector; frame time is integration time divided by observation efficiency
- photon noise is now computed on the observation-efficiency-corrected signal
- packaging and dependency management moved from Poetry to uv
- logging moved to ``structlog``
- ``wl_interpolate`` reworked to use argsort + inverse mapping, avoiding O(n^2) lookups and extra copies
- ExoSim can now run without any source (no input SED)
- versioning is now derived from git tags via setuptools-scm; releases are cut with ``nox -s release``

Fixed
-----

- normalization in ``Signal`` now handles custom units correctly
- foreground is now decimated before being added to the focal plane instead of summed
- inverted parameters in the wavelength-centering equation, to avoid a polynomial inversion
- wrong wavelength order for ``loadPsfPaos``

[2.1.1_] - CLI Fixed
====================
Fixed
-----
- missing summary for cli.

[2.1.0_] - Hello Python 3.12
============================
Added
-----
- added unit normalization in Signal

Changed
-------
- dropped support for Python 3.9 and 3.10. Now supports only Python >3.12
- test framework changed into pytest
- added default value for low frequency time grid



[2.0.1_] - stable release
=========================
Added
-----
- improved exosim CLI with new click commands
- option to load optical elements from .hdf5 files (LoadOpticalElementHDF5)
- option to parse options file replacing a custom keyword with a value (LoadOptions)
- added codemeta.json file for better metadata management
- warning for misuse of oversampling factor and intra-pixel response function
- added support for wavelength dependent limb darkening
Changed
-------
- updated citation information
- rp in astronomical signal is now binned with the same binning method as Signal
Fixed
-----
- Custom SED units and documentation (added missing angle in loadCustom.py)
- find keys is not case sensitive anymore
- cosmic rays now work for low rates
- fixed elliptical PSF from PAOS
- ADC offset implemented as trigger offset (no negative values)
- astronomical signal now is weighted by the stellar flux on the detector

[2.0.0-rc2_] - ADC automode fix and minor improvements
======================================================
Added
-----
- boundaries for random amplitude in gain noise
- option to force non-time-dependent PSF for LoadPsfPaos (`time_dependence` parameter to `False`)
- option to slice jitter to save memory when the focal plane is sampled at high frequencies (`slicing` parameter to `True`)
Changed
-------
- dependencies versions updated to support `Poetry` for Python 3.10
Fixed
-----
- added offset and "auto" mode to ADC
- removed Numba in populateFocalPlane (better numerical accuracy)
- interp2d replaced with RectBivariateSpline in LoadPsfPaos to support Scipy 1.10+

[2.0.0-rc1_] - Scipy compatibility fix
======================================
Added
-----
- .npy input support for pixel non-linearity coefficients (LoadPixelsNonLinearityMapNumpy)
- multiplicative noise simulator (AddGainNoise)

Fixed
-----
- replaced scipy.convolve with scipy.signal.convolve
- ADC now works with unsigned integers

[v2.0.0-rc0_] - Release Candidate
================================
Cleaned repository

.. _v2.0.0-rc0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.0.0-rc0
.. _2.0.0-rc1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.0.0-rc1
.. _2.0.0-rc2: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.0.0-rc2
.. _2.0.1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.0.1
.. _2.1.0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.1.0
.. _2.1.1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.1.1

.. _2.2.0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.0

.. _2.2.1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.1

.. _2.2.2: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.2

.. _2.2.3: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.3

.. _2.2.4: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.4

.. _2.2.5: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.2.5

.. _2.3.0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.3.0

.. _2.4.0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.4.0

.. _2.4.1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.4.1

.. _2.4.2: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.4.2

.. _2.4.3: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.4.3

.. _2.5.0: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.5.0

.. _2.5.1: https://github.com/arielmission-space/ExoSim2.0/releases/tag/v2.5.1

.. _keepachangelog: https://keepachangelog.com/en/1.0.0/
.. _semver: https://semver.org/spec/v2.0.0.html

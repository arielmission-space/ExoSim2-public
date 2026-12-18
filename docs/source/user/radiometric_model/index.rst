.. _radiometric:

=================
Radiometric model
=================

The radiometric model in `ExoSim` is a fast way to estimate the channel
parameters and the performance metrics. It runs as a recipe,
:class:`~exosim.recipes.radiometric_model.RadiometricModel` (see :ref:`recipe`).

In this guide we follow the pipeline of
:class:`~exosim.recipes.radiometric_model.RadiometricModel`, step by step, and
we list the methods and the tasks each step uses.

Operating modes
^^^^^^^^^^^^^^^

The radiometric model has **three operating modes**, and the recipe chooses the
right one by itself, looking at the configuration and at the input files:

1. **Target-list mode**: used when ``targetlist_filepath`` is set in the sky
   configuration. The recipe reads several targets from a CSV file, and builds a
   focal plane and a radiometric estimate for each of them. See
   :ref:`target_list_mode`.

2. **Existing focal-plane mode**: used when the output file already exists and
   contains focal-plane data, but no target list is given. The recipe loads that
   focal plane and computes the radiometric estimates from it directly. See
   :ref:`existing_fp`.

3. **Single-source mode**: used for a single-source configuration when no
   existing focal plane is found. The recipe first builds a new focal plane for
   the source, and then computes the radiometric estimates. See
   :ref:`non_existing_fp`.

Common radiometric pipeline
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Whatever the operating mode, the core pipeline for the signal estimation and the
noise computation is the same.

**Signal estimation.** We start from a focal plane, either an existing one or a
newly created one. The first steps build the radiometric table and fill it:

.. image:: _static/prepare-radiometric.png
    :width: 600
    :align: center

1. **Wavelength binning**: build the wavelength grid of the radiometric table
   (see :ref:`wavelength bin`).
2. **Aperture estimation**: estimate the aperture sizes and the pixel counts
   used for the photometry (see :ref:`estimate apertures`).
3. **Signal calculation**: estimate the source and the background signals with
   aperture photometry (see :ref:`estimate signals`).
4. **Saturation analysis**: compute the detector saturation times (see
   :ref:`saturation_time`).

**Noise estimation.** Once the radiometric table is ready, we can estimate the
noise coming from the different sources:

.. image:: _static/radiometric-common.png
    :width: 600
    :align: center

1. **Multiaccum factors**: compute the factors of the multiaccum readout scheme
   (see :ref:`multiaccum`).
2. **Photon noise**: estimate the photon noise contributions (see
   :ref:`photon noise`).
3. **Total noise**: combine all the noise sources into one (see
   :ref:`total noise`).

Guide contents
^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   Operating modes <operating_modes>
   Wavelength binning <wavelength_bin>
   Estimate apertures <estimate_apertures>
   Estimate signal <estimate_signal>
   Timing model <timing_model>
   Multiaccum <multiaccum>
   Photon noise <photon_noise>
   Read noise <read_noise>
   Dark current noise <dark_current_noise>
   Custom noise <custom_noise>
   Total noise <total_noise>

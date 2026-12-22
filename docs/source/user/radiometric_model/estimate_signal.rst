.. _estimate signals:

================
Estimate signals
================

The radiometric model estimates several signals, and each one comes from a
different focal plane:

+ source
+ foreground
+ sub-foregrounds


Source and foreground signal
----------------------------

The source and the foreground signals are estimated in the same way, with
aperture photometry on the same apertures, each starting from its own focal
plane. By default this is done for each channel by the
:class:`~exosim.tasks.radiometric.compute_signals_channel.ComputeSignalsChannel`
task.

:class:`~exosim.tasks.radiometric.compute_signals_channel.ComputeSignalsChannel`
needs a radiometric table with the apertures listed and a focal plane. It runs
:class:`~exosim.tasks.radiometric.aperture_photometry.AperturePhotometry` on them
and returns the results.

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <signal_task> ComputeSignalsChannel </signal_task>
            ...
        </radiometric>

    </channel>

Inside :class:`~exosim.recipes.radiometric_model.RadiometricModel` this task is
handled by
:func:`~exosim.recipes.radiometric_model.RadiometricModel.compute_source_signals`
for the source focal plane and by
:func:`~exosim.recipes.radiometric_model.RadiometricModel.compute_foreground_signals`
for the foreground. To use the default task in a script, on a channel, it is
enough to do:

.. code-block:: python

    import exosim.tasks.radiometric as radiometric

    computeSignalsChannel = radiometric.ComputeSignalsChannel()
    photometry = computeSignalsChannel(table=table,
                                       focal_plane=focal_plane)

where `table` is the wavelength radiometric table with the apertures and
`focal_plane` is the source or the foreground focal-plane array of the channel.

.. caution::
    If the `signal_task` keyword is missing from the channel description, the
    default
    :class:`~exosim.tasks.radiometric.compute_signals_channel.ComputeSignalsChannel`
    task is used. See :ref:`Custom Tasks` to learn how to develop a custom
    :class:`~exosim.tasks.task.Task`.

The default
:class:`~exosim.tasks.radiometric.compute_signals_channel.ComputeSignalsChannel`
task reads the centres, the sizes and the shapes of the apertures from the
radiometric table, and uses them to run the aperture photometry with
photutils, with the exact overlap of each pixel and the aperture. The sum is
the ``aperture_sum`` of :func:`photutils.aperture.aperture_photometry`, which
is deprecated since photutils 3.1: from that version ExoSim uses
:class:`photutils.aperture.AperturePhotometry`.


Foreground sub-focal-plane signals
----------------------------------

If at least one foreground has the `isolate` option enabled, there are extra
focal-plane contributions that the radiometric table needs. As mentioned in
:ref:`sub focal planes`, these focal planes are stored in a dedicated group. A
default :class:`~exosim.tasks.task.Task`,
:class:`~exosim.tasks.radiometric.compute_sub_frg_signals_channel.ComputeSubFrgSignalsChannel`,
estimates their contribution. Like
:class:`~exosim.tasks.radiometric.compute_signals_channel.ComputeSignalsChannel`,
it runs :class:`~exosim.tasks.radiometric.aperture_photometry.AperturePhotometry`,
on the same apertures used for the source and for the general foreground focal
planes. The task is named in the description document:

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <sub_frg_signal_task> ComputeSubFrgSignalsChannel </sub_frg_signal_task>
            ...
        </radiometric>

    </channel>

Inside :class:`~exosim.recipes.radiometric_model.RadiometricModel` this task is
handled by
:func:`~exosim.recipes.radiometric_model.RadiometricModel.compute_sub_foregrounds_signals`.
To use the default task in a script, on a channel, it is enough to do:

.. code-block:: python

    import exosim.tasks.radiometric as radiometric

    computeFrgSignalsChannel = radiometric.ComputeSubFrgSignalsChannel()
    signal_table = computeFrgSignalsChannel(table=table,
                                            ch_name=ch,
                                            input_file=input,
                                            parameters=description)

where `table` is the wavelength radiometric table with apertures, `ch_name` is
the channel name, `input_file` is the input HDF5 file with the focal planes, and
`parameters` is the dictionary with the aperture-photometry information from the
`xml` file.

.. caution::
    If the `sub_frg_signal_task` keyword is missing from the channel description,
    the default
    :class:`~exosim.tasks.radiometric.compute_sub_frg_signals_channel.ComputeSubFrgSignalsChannel`
    task is used. See :ref:`Custom Tasks` to learn how to develop a custom
    :class:`~exosim.tasks.task.Task`.

.. role:: xml(code)
   :language: xml

.. _Instantaneous readout:

=====================
Instantaneous readout
=====================

Now we have everything we need to simulate the instantaneous readout.

Focal-plane sub-exposures
=========================

Two tasks take care of this. The first one,
:class:`~exosim.tasks.subexposures.prepare_instantaneous_read_out.PrepareInstantaneousReadOut`,
gets everything ready: it scales the jitter to the channel focal plane with
:class:`~exosim.tasks.subexposures.estimate_ch_jitter.EstimateChJitter` (see
:ref:`ch_jitter`), and computes the reading scheme with
:class:`~exosim.tasks.subexposures.compute_reading_scheme.ComputeReadingScheme`
(see :ref:`reading_scheme`). The second one,
:class:`~exosim.tasks.subexposures.instantaneous_read_out.InstantaneousReadOut`,
uses the result to read the focal plane and build the sub-exposures.

Preparing the output datacube
-----------------------------

Then
:class:`~exosim.tasks.subexposures.instantaneous_read_out.InstantaneousReadOut`
builds the output. It has :math:`counts` units, so it is a
:class:`~exosim.models.signal.Counts` object. The datacube can grow quickly, so
it is initialised as a cached :class:`~exosim.models.signal.Signal` (see
:ref:`cached`). Its time axis holds the acquisition time of each sub-exposure.

For every time step, the datacube has the shape of the focal plane without the
oversampling factor (see :ref:`detector geometry`), and it has one time step per
expected sub-exposure, that is the total number of NDRs in the reading scheme.
So, if each ramp is sampled with 3 groups of 2 NDRs, there are 6 NDRs per ramp
and therefore 6 sub-exposures. If each ramp lasts 60 s, sampling 8 hours of
observation needs 480 ramps, or 2880 sub-exposures. For a :math:`64 \times 64`
focal plane stored as ``float64`` (8 bytes per value), that is
:math:`2880 \cdot 64 \cdot 64 \cdot 8 \approx 90` MB.

This number grows fast. For a bright target the saturation time can drop to, say,
1 s, and with a 1 s ramp 8 hours of observation are 172800 sub-exposures, or
about 5.3 GB. This is why the datacube is cached and processed in chunks. The
chunk size is 2 MB by default, and the user can change it with:

.. code-block:: python

    RunConfig.chunk_size = N

where `N` is the size in MB.

.. note::
    We use ``float64`` instead of ``float32`` because of the numerical precision
    required for the convolved focal plane. ``float32`` would lose precision, and
    this would show up in the final results as a non-conservation of the total
    incoming power.

Filling the output datacube
---------------------------

The main steps of the instantaneous readout are summarised in this figure:

.. image:: _static/instantaneous_readout.png
    :width: 600
    :align: center


Once the output is ready, `ExoSim` iterates over the chunks, using the
:class:`h5py.Dataset` methods (see also :ref:`cached`), and takes a slice of
sub-exposures at a time. Each sub-exposure in the slice has a set of simulation
time steps associated with it, one per `high_frequencies_resolution` unit. For
each of these time steps, `ExoSim`:

- recovers the jitter offsets in the spectral and spatial directions and
  rounds them to the nearest sub-pixel. Earlier versions truncated them towards
  zero, which shrank the jitter amplitude by 7 to 12%;
- selects the low-frequency-sampled focal plane for that time step;
- removes the focal-plane oversampling factor by shifting the focal plane by the
  offset and reading one sub-pixel per physical pixel. Without jitter the
  physical pixel ``m`` is read on its centre sub-pixel, ``osf * m + osf // 2``,
  the same convention used by every other reader of the focal plane.

The focal plane is sampled at a different cadence from the sub-exposures, so the
sub-exposure signal carries a new metadata key, `focal_plane_time_indexes`. This
array is as long as the sub-exposure time axis and gives, for each time step, the
index of the focal plane used for that sub-exposure.

.. note::
    This is where the oversampling factor matters. If the oversampling factor is
    smaller than the jitter amplitude in pixels, the jitter has no effect on the
    final product. For this reason the oversampling factor should be calibrated
    to the expected jitter amplitude in the channel.

All the jittered focal planes of the same sub-exposure are then averaged. The
resulting sub-exposure is multiplied by its integration time, to move from the
:math:`ct/s` of the focal plane to the :math:`ct` of the sub-exposure, and it is
written back to the output datacube.

We can do all this with:

.. code-block:: python

        import exosim.tasks.subexposures as subexposures

        pointing_jitter = (jitter_spa, jitter_spe, jitter_time)

        prepareInstantaneousReadOut = subexposures.PrepareInstantaneousReadOut()
        readout_parameters, integration_times = prepareInstantaneousReadOut(
                                main_parameters=main_parameters,
                                parameters=payload_parameters['channel'][ch],
                                focal_plane=focal_plane,
                                pointing_jitter=pointing_jitter,
                                output_file=output_file)

        instantaneousReadOut = subexposures.InstantaneousReadOut()
        se_out = instantaneousReadOut(
                                parameters=payload_parameters['channel'][ch],
                                readout_parameters=readout_parameters,
                                focal_plane=focal_plane,
                                pointing_jitter=pointing_jitter,
                                output_file=output_file)

Here ``main_parameters`` is the main configuration dictionary,
``payload_parameters`` is the payload configuration dictionary and ``ch`` is the
channel name. ``focal_plane`` is the focal plane of the channel. ``jitter_spa``
and ``jitter_spe`` are the jitter positions in :math:`deg` in the spatial and
spectral directions, and ``jitter_time`` is their time grid. ``output_file`` is
an output file, as described in :ref:`cached`.

.. note::
    Because of the physics of the problem, the total power collected on the
    focal plane is not always conserved. For debugging, the user can force the
    conservation by setting, in the channel configuration file,
    :xml:`<force_power_conservation> True </force_power_conservation>`.


Focal-plane oversampling for small jitter effects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The jitter effect can be too small to be captured by the chosen oversampling
factor. In that case the focal plane is resampled, so that the jitter RMS spans
at least 3 sub-pixels. The number of sub-pixels can be set by the user:

.. code-block:: xml

    <channel> channel_name
        <detector>
        <jitter_rms_min_resolution> 10 </jitter_rms_min_resolution>
        </detector>
    </channel>

Here 10 sub-pixels are used, while the default is 3. Small numbers are enough for
a random jitter, because 3 sub-pixels more than cover a normally distributed
noise effect. Larger numbers may be needed to sample a pointing drift. Be
careful with this number, because an incorrect number of sub-pixels can produce a
digitisation effect on the photometry.

The magnification is computed by
:class:`~exosim.tasks.subexposures.prepare_instantaneous_read_out.PrepareInstantaneousReadOut`,
while the resampling itself is done by the
:func:`~exosim.tasks.subexposures.instantaneous_read_out.InstantaneousReadOut.oversample`
method of
:class:`~exosim.tasks.subexposures.instantaneous_read_out.InstantaneousReadOut`,
which uses :class:`scipy.interpolate.RectBivariateSpline`. If the original
oversampled focal plane is Nyquist sampled, the signal information is conserved.
The resampling keeps the centre of each physical pixel fixed. With a base
oversampling factor :math:`n` and a magnification :math:`m`, the centre of the
pixel :math:`k` is the sub-pixel :math:`n k + \lfloor n/2 \rfloor` before the
resampling and the sub-pixel :math:`n m k + \lfloor n m / 2 \rfloor` after it,
and the two are the same position on the focal plane for any :math:`n` and
:math:`m`. If ``force_power_conservation`` is enabled, the total power is that
of the focal plane before the magnification.

The magnification can also be imposed:

.. code-block:: xml

    <channel> channel_name
        <detector>
        <jitter_resampler_mag> 2 </jitter_resampler_mag>
        </detector>
    </channel>

Here we tell the code to use a resampler magnification of `2`. With a base
oversampling factor of `4`, each pixel is now resampled at :math:`4 \times 2 = 8`.
If this magnification is still not enough to sample the jitter RMS with 3
sub-pixels, the code computes and applies the right factor.

.. note::
    The magnification and the minimum RMS resolution are two sides of the same
    coin.

.. _sub-exposures creation:

=============
Sub-exposures
=============

The second step of an `ExoSim` simulation is the creation of the `sub-exposures`
from the instrument focal planes. By `sub-exposure` we mean a focal plane
sampled at the same cadence as the NDRs.

To understand the idea of sub-exposures, we first need to talk a little about
how the detector samples a ramp. While the photons reach the focal plane, each
pixel converts them into electrons and collects them. We can think of a pixel as
an accumulator of charge, which fills up as time passes. When it is full, a reset
empties it and the pixel starts collecting again. The focal plane is read during
the accumulation, and the multiaccum reading scheme sets how many NDRs this
produces. Here we assume that the readout of the detector is instantaneous, and
we call the focal planes read in this way `sub-exposures`.

Sub-exposures and NDRs differ in two things. The sub-exposures of one ramp are
**not** summed together, while the NDRs are. And the detector effects that go
into the NDRs are not applied to the sub-exposures yet, because they are added
later, as the last step in `ExoSim 2.0`. So each sub-exposure is an integrated
image of what happened between the previous detector action and the time of the
sub-exposure.

.. note::
    This model considers only *instantaneous readout* of the detector.

To produce the sub-exposures we need a simulation cadence with a higher frequency
than the one used to sample the focal plane. We set it in the channel
configuration file as `readout_frequency`:

.. code-block:: xml

    <channel> channel name
        <readout>
            <readout_frequency unit ='s'> 0.1 </readout_frequency>
        </readout>
    </channel>

The user can also give `readout_frequency` in :math:`Hz` instead of :math:`s`.

Let's see an example. The figure below shows a reading scheme with a
mid-frequency resolution of 0.01 s, which we call the `simulation clock`. The
other quantities in the figure are written as a number of simulation-clock units.
The detector saturates in :math:`60 \, s`, which is the exposure time, and the
ramp is sampled with 3 groups of 2 NDRs each. For the first :math:`0.2 \, s` the
detector is kept in the ground state (GND), which is :math:`2` simulation-clock
units. For the last :math:`0.2 \, s` (:math:`2` units) it is in reset mode (RST).
So the time available to sample the ramp is :math:`60 - 0.2 - 0.2 = 59.6 \, s`,
or :math:`596` units. The readout cadence is :math:`0.1 \, s`, so the first
sub-exposure of the first group is read after :math:`0.1 \, s` (:math:`1` unit),
and the second one after another :math:`0.1 \, s`. In every group the two
sub-exposures are :math:`1` unit apart, while the groups are :math:`29.6 \, s`
(:math:`296` units) apart. This example is adapted from Rauscher and Fox et al.
2007 (http://iopscience.iop.org/article/10.1086/520887/pdf).

.. image:: ../tools/_static/reading_ramp.png
    :width: 600
    :align: center

The figure reports the duration of the states along the top, and the start of each
group along the bottom. We'll see later (:ref:`reading_scheme`) how to design such
a scheme, but these numbers were estimated with one of the :ref:`tools`,
:ref:`readout_scheme_calculator`.

Because of the pointing jitter, each simulation-clock unit corresponds to a
different realisation of the focal plane, and all of these realisations are used
in the simulation.

The next figure shows the concept of `sub-exposures`, where each colour is the
area collected in a different sub-exposure.

.. image:: _static/reding_ramp_se_explained.png
    :width: 600
    :align: center

A recipe, :class:`~exosim.recipes.create_sub_exposures.CreateSubExposures`,
automates the creation of the sub-exposures. In this section we go through the
steps it follows.

.. toctree::
   :maxdepth: 1

   Pointing jitter <pointing_jitter>
   Reading scheme <reading_scheme>
   Instantaneous readout <instantaneous_readout>
   Astronomical signal <astronomical_signal>
   Finalising the sub-exposures <finalising_sub_exposures>
   Automatic recipe <pipeline>

The whole flow is summarised here:

.. image:: _static/sub-exposure.png
    :align: center

`ExoSim` also has a dedicated plotter,
:class:`~exosim.plots.sub_exposures_plotter.SubExposuresPlotter`, described in
:ref:`sub-exposures plotter`.

.. _ndrs creation:

====
NDRs
====

Finally, we can produce the NDRs.

The flow is summarised in the figure below, where the tasks are grouped into
blocks to make it easier to follow.

.. image:: _static/ndrs.png
    :align: center

In the following pages we discuss each step in turn.

.. note::
    All of these steps operate on cached data. So the result of each step is not a
    new dataset, but the input dataset with its values overwritten.

A recipe, :class:`~exosim.recipes.create_ndrs.CreateNDRs`, automates the creation
of the NDRs.

`ExoSim` also has a dedicated plotter,
:class:`~exosim.plots.ndrs_plotter.NDRsPlotter`, described in :ref:`ndrs plotter`.

.. toctree::
    :maxdepth: 1

    Dark current <darkcurrent>
    Shot noise <shot_noise>
    Cosmic rays <cosmic_rays>
    Accumulate NDRs <accumulate>
    KTC noise <reset_bias>
    Dead pixels <dead_pixels>
    Pixel non-linearity and saturation <pixel_non_linearity>
    Gain drift <gain_drift>
    Read noise <readnoise>
    Analog-to-digital conversion <analogtodigtital>
    Merge NDRs and results <results>
    Automatic recipe <pipeline>

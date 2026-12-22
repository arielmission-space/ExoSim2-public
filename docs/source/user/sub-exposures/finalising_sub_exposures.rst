.. role:: xml(code)
   :language: xml

.. _finalising readout:

============================
Finalising the sub-exposures
============================

Add background sub-exposures
============================

There can be more than one source in the field of view (see
:ref:`multiple_sources`), so ExoSim can add the background to the sub-exposures.
The background stars are read with the same procedure and the same readout
parameters as the target star (see :ref:`Instantaneous readout`). The resulting
sub-exposures are added to the focal-plane sub-exposures and stored back in the
output.

To include the background, we enable it in the configuration file:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <add_background_to_se> True </add_background_to_se>
        </detector>
    </channel>


Add foreground sub-exposures
============================

As we did for the focal planes, once the sub-exposures are complete we handle the
diffuse-light foregrounds.

To include the foregrounds, we enable them in the configuration file:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <add_foregrounds_to_se> True </add_foregrounds_to_se>
        </detector>
    </channel>

If the keyword is missing, the foregrounds are included by default.

For each sub-exposure in the output, ExoSim selects the foreground focal plane
that matches its acquisition time and multiplies it by the integration time. The
resulting foreground sub-exposure is added to the focal-plane sub-exposure and
stored back in the output.

The :class:`~exosim.tasks.subexposures.add_foregrounds.AddForegrounds` task takes
care of this:

.. code-block:: python

        import exosim.tasks.subexposures as subexposures

        addForegrounds = subexposures.AddForegrounds()
        se_out = addForegrounds(subexposures=se_out, frg_focal_plane=frg_fp,
                                integration_time=integration_times)

using the quantities defined above.


Resulting sub-exposure
======================

The resulting sub-exposures look similar to this:

.. image:: _static/subexposures_plotter-Page-1.png
    :width: 600
    :align: center

.. image:: _static/subexposures_plotter-Page-2.png
    :width: 600
    :align: center

These examples were produced with the procedure described in
:ref:`sub-exposures plotter`.

.. _qe_map:

Quantum-efficiency variation
============================

Each pixel of the focal plane has a slightly different quantum efficiency (QE).
`ExoSim` can simulate this by varying the normalisation of the pixel QEs.

To do it, the user can write a custom :class:`~exosim.tasks.task.Task` (see
:ref:`Custom Tasks`), or use the default
:class:`~exosim.tasks.subexposures.load_qe_map.LoadQeMap` task, which loads a
pre-computed QE variation map from an `.h5` file. If the user has their own map, a
custom task can load it into a :class:`~exosim.models.signal.Signal`. Otherwise,
`ExoSim` includes a tool (:ref:`tools`) that creates a QE variation map (see
:ref:`quantum_efficiency_map`), which can be stored and reused in later
simulations.

The task that loads the QE variation map is named under the channel detector
configuration, with the `qe_map_task` keyword. Here is the example with the
default :class:`~exosim.tasks.subexposures.load_qe_map.LoadQeMap` task:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <qe_map_task> LoadQeMap </qe_map_task>
            <qe_map_filename> __ConfigPath__/data/payload/qe_map.h5 </qe_map_filename>
        </detector>
    </channel>

The `qe_map_filename` keyword gives the QE variation map to use for every
channel of the payload.

The map can also be a plain NumPy array (see the `NumPy documentation
<https://numpy.org/devdocs/reference/generated/numpy.lib.format.html>`_), parsed
by the :class:`~exosim.tasks.subexposures.load_qe_map_numpy.LoadQeMapNumpy` task:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <qe_map_task> LoadQeMapNumpy </qe_map_task>
            <qe_map_filename> qe_map.npy </qe_map_filename>
        </detector>
    </channel>

The :class:`~exosim.tasks.subexposures.apply_qe_map.ApplyQeMap` task applies the map
to every focal plane in the channel. The QE variation map can be time-dependent
but sampled at a different cadence from the sub-exposures, so the sub-exposure
signal carries a new metadata key, `qe_variation_map_index`. This array is as
long as the sub-exposure time axis and gives, for each time step, the index of
the QE variation map realisation applied to that sub-exposure.

If no QE variation map is provided, the code skips this step and raises a
warning.

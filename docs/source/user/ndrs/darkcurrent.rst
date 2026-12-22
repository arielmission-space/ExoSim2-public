.. _darkcurrent:

============
Dark current
============

The dark current is added to each sub-exposure with the `dark_current` keyword:

.. code-block:: xml

    <channel> channel
        <detector>
            <dark_current> True </dark_current>
        </detector>
    </channel>

and it is disabled by setting `dark_current` to `False`.

By default the dark current is added by
:class:`~exosim.tasks.detector.add_constant_dark_current.AddConstantDarkCurrent`,
which, as the name says, adds a constant flux to every pixel:

.. code-block:: xml

    <channel> channel
        <detector>
            <dark_current> True </dark_current>
            <dc_task> AddConstantDarkCurrent </dc_task>
            <dc_mean unit="ct/s"> 5 </dc_mean>
        </detector>
    </channel>

With this configuration, the code adds
:math:`5 \, ct/s \times t_{s, \,int}` to each pixel, where
:math:`t_{s, \,int}` is the sub-exposure integration time.

If we want each pixel to have a different dark current, which can also evolve in
time, we can replace this with a dark current map. A custom task can replace
:class:`~exosim.tasks.detector.add_constant_dark_current.AddConstantDarkCurrent`
(see :ref:`Custom Tasks`).

A map-based implementation is provided for NumPy array input (see the `NumPy
documentation
<https://numpy.org/devdocs/reference/generated/numpy.lib.format.html>`_),
:class:`~exosim.tasks.detector.add_dark_current_map_numpy.AddDarkCurrentMapNumpy`:

.. code-block:: xml

    <channel> channel
        <detector>
            <dark_current> True </dark_current>
            <dc_task> AddDarkCurrentMapNumpy </dc_task>
            <dc_map_filename> dark_map.npy </dc_map_filename>
        </detector>
    </channel>

.. note::
    The user can develop custom versions of this task (see :ref:`Custom Tasks`).

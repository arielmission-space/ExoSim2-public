.. _dead_pixel_map:

===============
Dead pixels map
===============

The :class:`~exosim.tools.dead_pixels_map.DeadPixelsMap` tool creates dead-pixel
maps for use in `ExoSim`. We give it the number of dead pixels in the channel, and
it scatters them at random over the focal plane.

The number is set in the tool input parameters:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <dp_mean> 10 </dp_mean>
        </detector>
    </channel>

Then run the tool:

.. code-block:: python

    import exosim.tools as tools

    tools.DeadPixelsMap(options_file='tools_input_example.xml',
                        output='data/payload')

It writes one ``.csv`` file per channel with the coordinates of the dead pixels.
The result looks like this:

.. image:: _static/dp_map.png
    :width: 500
    :align: center

If the exact number of dead pixels is not known, we can add its uncertainty:

.. code-block:: xml

    <channel> channel_name
        <detector>
            <dp_mean> 10 </dp_mean>
            <dp_sigma> 1 </dp_sigma>
        </detector>
    </channel>

The tool then draws the number of dead pixels from a normal distribution centred
on ``dp_mean`` with standard deviation ``dp_sigma``.

The ``.csv`` files can then be passed to
:class:`~exosim.tasks.detector.apply_dead_pixel_map.ApplyDeadPixelsMap`, described in
:ref:`dead_pixels`.

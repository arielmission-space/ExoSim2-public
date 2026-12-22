.. _estimate apertures:

==================
Estimate apertures
==================

Once the wavelength table is ready, the next step is to estimate the size of the
apertures we use for the photometry. By default this is done by
:class:`~exosim.tasks.radiometric.estimate_apertures.EstimateApertures`, which
has many options. The user can also replace it with a custom task (see
:ref:`Custom Tasks`). The aperture task is named under the `radiometric` keyword:

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

Inside :class:`~exosim.recipes.radiometric_model.RadiometricModel` this task is
handled by
:func:`~exosim.recipes.radiometric_model.RadiometricModel.compute_apertures`.
To use the default task in a script, on a channel, it is enough to do:

.. code-block:: python

    import exosim.tasks.radiometric as radiometric

    estimateApertures = radiometric.EstimateApertures()
    aperture_table = estimateApertures(table=table,
                                       focal_plane=focal_plane,
                                       description=description['radiometric']['aperture_photometry'],
                                       wl_grid=wl_grid)

where `table` is the wavelength radiometric table, `focal_plane` is the source
focal-plane array of the channel, `description` is the dictionary with the
aperture-photometry information from the `xml` file, and `wl_grid` is the
wavelength grid of the focal plane.

.. caution::
    If the `apertures_task` keyword is missing from the channel description, the
    default
    :class:`~exosim.tasks.radiometric.estimate_apertures.EstimateApertures` task
    is used. See :ref:`Custom Tasks` to learn how to develop a custom
    :class:`~exosim.tasks.task.Task`.

The :class:`~exosim.tasks.task.Task` returns a
:class:`~astropy.table.QTable` with the centres, the sizes and the shapes of the
apertures of the channel.

====================    ====================================================
keyword                 content
====================    ====================================================
spectral_center         centre of the aperture in the spectral direction
spectral_size           size of the aperture in the spectral direction
spatial_center          centre of the aperture in the spatial direction
spatial_size            size of the aperture in the spatial direction
aperture_shape          shape of the aperture (rectangular or elliptical)
====================    ====================================================

Centres and sizes are in pixels, with the convention of :mod:`photutils`: the
centre of pixel :math:`i` is at :math:`i`, so an axis of :math:`n` pixels goes
from :math:`-0.5` to :math:`n - 0.5`. The apertures that follow the PSF are
centred on the pixel :math:`n // 2` of each axis, where the focal plane puts the
PSF. The modes that sum a whole row or column are centred on :math:`(n - 1) / 2`
and are :math:`n` pixels long, so they cover every pixel.

The rest of this page describes the options of the
:class:`~exosim.tasks.task.Task`.

Spectral and spatial modes
==========================

The spectral and spatial modes decide how the focal-plane data are summed in the
two directions. We can combine them, so the user has full control over the
summing method.

Spectral modes
--------------

The spectral mode is set with the `spectral_mode` keyword.

Rows
^^^^

With `spectral_mode` set to `row`, the aperture in the spectral direction has the
size needed to sum the full pixel row.

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <spectral_mode> row </spectral_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>


.. image:: _static/aperture_row.png
    :align: center



Wavelength solution
^^^^^^^^^^^^^^^^^^^^

With `spectral_mode` set to `wl_solution`, the size of the aperture in the
spectral direction comes from the width of the spectral bin in the radiometric
table (see :ref:`wavelength bin`).

.. code-block:: xml

    <channel> channel_name
        <type> spectrometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <spectral_mode> wl_solution </spectral_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

.. image:: _static/aperture_wl_solution.png
    :align: center

Spatial modes
-------------

Only one spatial mode is available. With `spatial_mode` set to `column`, the
aperture in the spatial direction has the size needed to sum the full pixel
column.


.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <spatial_mode> column </spatial_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

.. image:: _static/aperture_column.png
    :align: center

Use-case examples
-----------------

To sum all the pixel values of a photometer, we can use the automatic `full` mode
(shown below),

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <auto_mode> full </auto_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

or we can set the mode in each direction, and
:class:`~exosim.tasks.radiometric.estimate_apertures.EstimateApertures` sums all
the rows and columns:

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <spectral_mode> row </spectral_mode>
                <spatial_mode> column </spatial_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

To sum all the pixels along the columns of a spectral bin, for a spectrometer, we
combine the `column` and `wl_solution` modes:

.. code-block:: xml

    <channel> channel_name
        <type> spectrometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <spectral_mode> wl_solution </spectral_mode>
                <spatial_mode> column </spatial_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

Automatic modes
===============

:class:`~exosim.tasks.radiometric.estimate_apertures.EstimateApertures` also has
automatic modes, which search for the best aperture.

Elliptical apertures
--------------------

This mode is set with `auto_mode` equal to `elliptical`, and it runs
:func:`~exosim.utils.aperture.find_elliptical_aperture`. The function looks on
the focal plane for the elliptical aperture with the fewest pixels that encloses
at least the encircled energy set by the `EnE` keyword.

The `spectral_size` and `spatial_size` columns of an elliptical aperture are the
semi-axes :math:`a` and :math:`b` of the ellipse, as used by
:class:`photutils.aperture.EllipticalAperture`, and `aperture_size`, the number
of pixels used for the dark current and the read noise, is :math:`\pi a b`.
Aperture tables written before version 2.2.3 used :math:`\pi (a/2)(b/2)`, four
times too small, and should be regenerated.

Many ellipses hold the same energy, and the function looks for the smallest. Up to
version 2.4.1 it stopped on any of them, often a long and thin one, so the size
could change a lot after a tiny change of the focal plane. Tables written with
the `elliptical` and `rectangular` modes of those versions should be regenerated.

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <auto_mode> elliptical </auto_mode>
                <EnE> 0.91 </EnE>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

.. image:: _static/aperture_elliptical.png
    :align: center

Rectangular apertures
---------------------

This mode is set with `auto_mode` equal to `rectangular`, and it runs
:func:`~exosim.utils.aperture.find_rectangular_aperture`. The function looks on
the focal plane for the rectangular aperture with the fewest pixels that
encloses at least the encircled energy set by the `EnE` keyword.


.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <auto_mode> rectangular </auto_mode>
                <EnE> 0.91 </EnE>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

.. image:: _static/aperture_rectangular.png
    :align: center

Spectral-bin apertures
----------------------

This mode is set with `auto_mode` equal to `bin`, and it runs
:func:`~exosim.utils.aperture.find_bin_aperture`. The function looks for the
rectangular aperture with a fixed spectral size and the fewest pixels that
encloses at least the encircled energy set by the `EnE` keyword.


.. code-block:: xml

    <channel> channel_name
        <type> spectrometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <auto_mode> bin </auto_mode>
                <EnE> 0.91 </EnE>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

.. image:: _static/aperture_autobin.png
    :align: center

Full aperture
-------------

This mode is set with `auto_mode` equal to `full`, and it creates a rectangular
aperture with the size of the whole focal plane.

.. code-block:: xml

    <channel> channel_name
        <type> photometer </type>

        <radiometric>
            <aperture_photometry>
                <apertures_task> EstimateApertures </apertures_task>
                <auto_mode> full </auto_mode>
            </aperture_photometry>
            ...
        </radiometric>

    </channel>

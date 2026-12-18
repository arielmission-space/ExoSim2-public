.. _Focal plane creation:

====================
Focal plane creation
====================

The first step of an `ExoSim` simulation is building the instrument focal
planes. Here a `focal plane` is **time-dependent**, because it has to capture
the low-frequency variations over the observation. The recipe
:class:`~exosim.recipes.create_focal_plane.CreateFocalPlane` does the whole
process automatically, and this section explains the steps it goes through.

.. image:: _static/road_to_focal_plane.png
    :width: 600
    :align: center

As the figure shows, the simulation starts from the light sources, and then it
adds the foregrounds and the optical contributions common to the whole
instrument. Only after that, for each channel, it estimates the channel optical
path and produces the detector focal plane.

.. toctree::
   :maxdepth: 1

   General settings <general>
   Sources <sky_sources>
   Foregrounds <foregrounds>
   Optical paths <optical_paths>
   Channel <channel>
   Focal plane <focal_plane_array>
   Sampled and PRF populations <sampled_vs_prf>
   Resulting focal planes <resulting_focal_plane>
   Automatic pipeline <pipeline>

Further capabilities of the focal-plane creation process are documented in:

.. toctree::
   :maxdepth: 1

   Telescope pointing and multiple sources <pointing>

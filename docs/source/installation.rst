.. _installation:

======================
Installation & updates
======================

These notes explain how to install `ExoSim` inside a Python virtual
environment. Python and `pip` must already be installed on your system. If they
are not, ask your system administrator to add them.

.. note::
    ExoSim 2 requires Python 3.12 or newer.

Create the virtual environment
==============================

You can create the virtual environment either with Anaconda or with a standard
Python installation.

.. tip::
    The Anaconda solution works on any platform, so the instructions below are
    valid on Windows, macOS and Linux.

.. tab-set::

    .. tab-item:: Anaconda |condaLogo|


        .. |condaLogo| image:: _static/conda-logo.png
                    :width: 50
                    :class: dark-light

        Assuming `Anaconda <https://www.anaconda.com/>`__ is installed on your
        system, open the Anaconda command shell (on a Unix system, just open a
        terminal).

        Create the virtual environment with:

        .. code-block:: console

            conda create --name ExoSimVE python=3.12

        The installer will ask whether you want to install some standard
        packages, and you should accept them.

        You can then activate or deactivate the virtual environment with:

        .. code-block:: console

            conda activate ExoSimVE
            conda deactivate


    .. tab-item:: Python venv |pythonLogo|



        .. |pythonLogo| image:: _static/python-logo.png
                        :width: 50
                        :class: dark-light


        With a standard Python installation we can still work in a virtual
        environment, as long as Python `virtualenv` is installed. On Linux:

        .. code-block:: console

            mkdir ExoSimVE
            virtualenv -p /usr/bin/python3.12 ExoSimVE

        Then activate the virtual environment. With csh, type:

        .. code-block:: console

            source ExoSimVE/bin/activate.csh

        (see the ``virtualenv`` documentation for other shells).

If you would rather not use a virtual environment, see :ref:`noVirtualEnv`.

.. _raw_installation:

Install the ExoSim package
==========================

Install ExoSim
--------------

.. _install pip:
.. _install git:

.. tab-set::

    .. tab-item:: Install from PyPI |PypiLogo|
        :sync: pypi

        .. |PypiLogo| image:: _static/pypi-logo.png
                        :width: 50
                        :class: dark-light

        ExoSim is published on PyPI. Install it with:

        .. code-block:: console

            pip install exosim

    .. tab-item:: Install from Git |GitLogo|
        :sync: git

        .. |GitLogo| image:: _static/Git-logo.png
                        :width: 50
                        :class: dark-light

        Clone ExoSim from the main Git repository:

        .. code-block:: console

            git clone https://github.com/arielmission-space/ExoSim2-public.git

        Move into the ExoSim folder:

        .. code-block:: console

            cd /your_path/ExoSim2.0

        ExoSim uses **uv** to manage the dependencies and to install the
        package. If you do not have uv yet, you can install it following the
        `official uv documentation
        <https://docs.astral.sh/uv/getting-started/installation/>`_.

        Once uv is available, install ExoSim with its development dependencies::

            uv sync --extra dev

To check that the installation succeeded, run:

.. code-block:: console

    python -c "import exosim"

If no error is raised, ExoSim was installed correctly. The `exosim` command is
now also available on the command line:

.. code-block:: console

    exosim


Optional extras
----------------

ExoSim declares a few optional dependency groups. Install the ones you need with
``pip install "exosim[<name>]"`` or, from a checkout, ``uv sync --extra <name>``:

``mcp``
    The :doc:`MCP server <user/mcp>` (``exosim-mcp``), which lets AI assistants
    query ExoSim's documentation and run its pipelines. It is self-contained,
    because the wheel already contains the knowledge base, the examples and the
    reference configurations. It uses the ``mcp`` SDK 2.x.

``mcp-embeddings``
    It adds a semantic retrieval backend to the MCP server (sentence-transformers,
    which pulls in PyTorch). Note that it does not include ``mcp``, so to install
    both use ``pip install "exosim[mcp,mcp-embeddings]"``.

``dev`` / ``docs``
    Development tooling (linting, tests, ``nox``) and the documentation build.


Uninstall ExoSim
----------------

ExoSim is installed as a standard Python package, so you can remove it from your
environment with:

.. code-block:: console

    pip uninstall exosim


Upgrade ExoSim
--------------

.. tab-set::

    .. tab-item:: Upgrade from PyPI |PypiLogo|
        :sync: pypi



        If you installed ExoSim from PyPI, update it with:

        .. code-block:: console

            pip install exosim --upgrade

    .. tab-item:: Upgrade from Git |GitLogo|
        :sync: git


        If you installed ExoSim from Git, pull the latest version over the old
        one, then move into the installation directory:

        .. code-block:: console

            cd /your_path/ExoSim2.0

        Update the environment with:

        .. code-block:: console

            uv sync --extra dev


Modify ExoSim
-------------

You can edit ExoSim's source code as you like. An editable install (``uv sync``,
or ``pip install -e .``) makes your changes effective immediately, without
reinstalling.

To develop new `ExoSim` features and contribute them back to the project, see
:ref:`guidelines`.

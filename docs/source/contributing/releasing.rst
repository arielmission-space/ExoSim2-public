.. _releasing:

=========================
Releasing ExoSim 2
=========================

This page describes how a new version of ExoSim 2 is produced, going from a
commit on ``develop`` to a package on PyPI and a mirrored release on the public
repository.

Overview
========

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Piece
     - Role
   * - ``develop``
     - The single active development branch. Every commit gets an automatic
       development version.
   * - ``main``
     - Holds the latest stable release only. Fast-forwarded by the release
       process; never committed to directly.
   * - ``setuptools-scm``
     - Derives the version from git tags. No version string is stored in the
       repository.
   * - ``changelog.d/``
     - Hand-written changelog fragments, merged into ``CHANGELOG.rst`` at
       release time by `scriv <https://scriv.readthedocs.io/>`__.
   * - ``nox -s release``
     - The one command that cuts a release: asks major/minor/patch, updates the
       changelog and metadata, pushes the ``vX.Y.Z`` tag.
   * - ``.github/workflows/release.yml``
     - Triggered by the tag. Builds, publishes to TestPyPI then PyPI, creates
       the GitHub Release.
   * - ``.github/workflows/sync-to-public.yml``
     - Mirrors ``main`` to ``arielmission-space/ExoSim2-public`` and replicates
       the GitHub Release there.

Versioning
==========

The version is computed by ``setuptools-scm`` from the git history:

* on a release tag ``vX.Y.Z``           → ``X.Y.Z``
* ``N`` commits after the last tag       → ``X.Y.(Z+1).devN``

Every commit on ``develop`` therefore has a unique development version that
complies with PEP 440, and this needs **no** bot commits and **no** ``-devN``
tags. The value is written to ``src/exosim/_version.py`` at build or install time
(this file is git-ignored), and it is available as ``exosim.__version__``.

To check the version of a working copy::

    uv run python -c "import exosim; print(exosim.__version__)"

Writing changelog entries
=========================

Changelog entries are **not** tied to individual commits. A unit of work may span
several commits, so we add one fragment describing it when the work is complete:

.. code-block:: console

    nox -s changelog-fragment

This opens an editor with a template. Uncomment the relevant categories
(``Added``, ``Changed``, ``Deprecated``, ``Removed``, ``Fixed``, ``Security``)
and write the entry in Keep a Changelog style. The file is created in
``changelog.d/`` with a unique name, so that parallel work never conflicts on the
changelog.

Fragments pile up on ``develop`` until the next release. At that point
``nox -s release`` merges them into ``CHANGELOG.rst`` under the new version
heading and deletes them.

Cutting a release
=================

From a clean, up-to-date ``develop`` checkout:

.. code-block:: console

    nox -s release

The script (``scripts/release.py``) will:

#. verify that you are on ``develop``, that the tree is clean and in sync with
   ``origin``, and that there is at least one changelog fragment.
#. run the quality gate (``ruff`` + ``pytest``). You can skip it with
   ``nox -s release -- --skip-checks``.
#. ask whether the bump is ``major``, ``minor`` or ``patch`` (you can also pass it
   directly: ``nox -s release -- minor``) and compute the next ``X.Y.Z`` from the
   last ``vX.Y.Z`` tag.
#. ask for a short **release name** (e.g. "CLI fixes"), which is used as the
   changelog heading, the git tag subject and the GitHub Release title.
#. run ``scriv collect`` to fold the fragments into ``CHANGELOG.rst`` under
   ``[X.Y.Z] - <name>``, add the release link and mirror the file into
   ``docs/source/``.
#. update ``CITATION.cff`` and ``codemeta.json``.
#. commit on ``develop`` as ``docs: release X.Y.Z``.
#. after a confirmation prompt, push ``develop``, fast-forward ``main`` and push
   the annotated tag ``vX.Y.Z``.

Pushing the tag triggers ``release.yml``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Job
     - Action
   * - ``build``
     - ``uv build`` + ``twine check``; asserts the built version equals the tag.
   * - ``testpypi``
     - Publishes to TestPyPI via OIDC trusted publishing.
   * - ``verify``
     - Installs ``exosim==X.Y.Z`` from TestPyPI in a clean environment and
       checks ``exosim.__version__``.
   * - ``pypi``
     - Publishes to PyPI via OIDC trusted publishing.
   * - ``github-release``
     - Creates the GitHub Release (title ``X.Y.Z — <name>``, notes from
       ``CHANGELOG.rst``, ``dist/*`` attached).
   * - ``mirror-release``
     - Waits for ``sync-to-public.yml`` to mirror the release commit, then
       clones the tag, release notes and wheels into
       ``arielmission-space/ExoSim2-public``.

``sync-to-public.yml`` mirrors ``main`` to the public repo on every push. The
release and the tag are cloned by ``mirror-release`` above, and not by a
``release: published`` trigger, because that trigger never fires for a release
created with ``GITHUB_TOKEN``.

One-time setup
==============

PyPI trusted publishing
-----------------------

Publishing uses `PyPI trusted publishing
<https://docs.pypi.org/trusted-publishers/>`__ (OpenID Connect), so no API tokens
are stored anywhere. To set it up, add a trusted publisher for the ``exosim``
project on **both** https://pypi.org and https://test.pypi.org:

============================  ===================
Field                         Value
============================  ===================
Owner                         ``arielmission-space``
Repository                    ``ExoSim2.0``
Workflow name                 ``release.yml``
Environment                   ``pypi`` (on PyPI) / ``testpypi`` (on TestPyPI)
============================  ===================

GitHub environments
-------------------

In ``arielmission-space/ExoSim2.0``, go to *Settings → Environments* and create
``pypi`` and ``testpypi``. If you want a human to approve the final upload, you
can also add a required reviewer on ``pypi``.

Branch protection
-----------------

The release script fast-forwards ``main`` with
``git push origin HEAD:main``. If ``main`` is branch-protected, there are two options. Either allow the
release author to bypass the protection, or merge ``develop`` into ``main``
through the GitHub UI or API and then run::

    git tag -a vX.Y.Z -m "Release X.Y.Z" && git push origin vX.Y.Z

The public mirror
=================

``arielmission-space/ExoSim2-public`` is a **one-way mirror** of ``main``. It has
no CI of its own. ``sync-to-public.yml`` uses ``rsync --delete`` and excludes the
private dev tooling (``.github/``, ``noxfile.py``, ``scripts/``,
``changelog.d/``, ``.pre-commit-config.yaml``) and the local build and coverage
artifacts. ``src/``, ``tests/`` and ``docs/`` are mirrored.

Do not commit to the public repository directly, because the next sync
overwrites any change made there.

Troubleshooting
===============

``setuptools-scm`` reports ``0.0.0``
    The build happened without the git history and tags, for example in a shallow
    clone. ``fallback_version`` in ``pyproject.toml`` prevents a hard failure, and
    on Read the Docs the ``post_checkout`` job fetches the tags.

``verify`` job fails to install from TestPyPI
    The TestPyPI index can lag a minute or two behind an upload, so the job retries
    for about 5 minutes. If a dependency is missing from TestPyPI, the
    ``--extra-index-url https://pypi.org/simple/`` fallback covers it.

The release commit is on ``develop`` but the push was aborted
    Run ``git reset --hard origin/develop`` to discard it and start over.

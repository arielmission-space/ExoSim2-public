# ExoSim 2

[![codecov](https://codecov.io/gh/arielmission-space/ExoSim2-public/graph/badge.svg?token=8LDBCU43CK)](https://codecov.io/gh/arielmission-space/ExoSim2-public)
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
![PyPI - Version](https://img.shields.io/pypi/v/exosim?label=pypi%20version&color=green)
![GitHub tag (with filter)](https://img.shields.io/github/v/tag/arielmission-space/ExoSim2-public?label=GitHub%20version&color=green)
[![Downloads](https://pepy.tech/badge/exosim)](https://pepy.tech/project/exosim)
[![Documentation Status](https://readthedocs.org/projects/exosim2-public/badge/?version=latest)](https://exosim2-public.readthedocs.io/en/latest/?badge=latest)
[![ascl.net](https://img.shields.io/badge/ascl-2503.031-blue.svg?colorB=262255)](https://ascl.net/2503.031)
[![DOI](https://img.shields.io/badge/doi-10.1007%2Fs10686--024--09976--2-blue?link=https%3A%2F%2Fdoi.org%2F10.1007%2Fs10686-024-09976-2)](https://doi.org/10.1007/s10686-024-09976-2)
[![arXiv](https://img.shields.io/badge/arXiv-2501.12809-red?link=https%3A%2F%2Farxiv.org%2Fabs%2F2501.12809)](https://arxiv.org/abs/2501.12809)
[![EMACS](https://img.shields.io/badge/EMAC-2504--003-blue)](https://emacs.gsfc.nasa.gov?cid=2504-003)
[![Ask DeepWiki](https://img.shields.io/badge/DeepWiki-Ask-0a7bbb)](https://deepwiki.com/arielmission-space/ExoSim2-public)
[![GitDiagram](https://img.shields.io/badge/GitDiagram-architecture-4c1)](https://gitdiagram.com/arielmission-space/ExoSim2-public)


## Introduction <a name="introduction"></a>

ExoSim 2 is the next generation of the Exoplanet Observation Simulator [ExoSim](https://github.com/ExoSim/ExoSimPublic) made for spectro-photometric observations of transiting exoplanets from space, ground and sub-orbital platforms. It is a complete rewrite in Python 3 with an object-oriented design, so users can replace each component with their own functions when required.


## Table of contents

- [ExoSim 2](#exosim-2)
  - [Introduction ](#introduction-)
  - [Table of contents](#table-of-contents)
  - [How to install ](#how-to-install-)
    - [Install from PyPI ](#install-from-pypi-)
    - [Install from source code ](#install-from-source-code-)
      - [Test your installation ](#test-your-installation-)
  - [Documentation ](#documentation-)
    - [Build the html documentation ](#build-the-html-documentation-)
    - [Build the pdf documentation  ](#build-the-pdf-documentation--)
  - [Agentic support for AI assistants](#agentic-support-for-ai-assistants)
  - [How to contribute ](#how-to-contribute-)
  - [How to cite](#how-to-cite)

## How to install <a name="how-to-install"></a>

### Install from PyPI <a name="install-from-source-code"></a>

ExoSim 2 is available on PyPI and can be installed via pip as

    pip install exosim


### Install from source code <a name="install-from-source-code"></a>

ExoSim 2 is compatible (tested) with Python 3.12 and 3.13

To install from source, clone the [repository](https://github.com/arielmission-space/ExoSim2-public/) and move into the directory.

Then use `pip` as

    pip install .


#### Test your installation <a name="test-your-installation"></a>


To test an installation made from source code, simply run these commands from the main ExoSim 2 folder:

    uv sync --extra dev
    uv run pytest tests

## Documentation <a name="documentation"></a>

ExoSim2 comes with an extensive documentation, which can be built using Sphinx.
The documentation includes a tutorial, a user guide and a reference guide.
The published documentation is at <https://exosim2-public.readthedocs.io/>.

An AI-generated overview of the codebase is also available on
[DeepWiki](https://deepwiki.com/arielmission-space/ExoSim2-public), and an
interactive architecture diagram on
[GitDiagram](https://gitdiagram.com/arielmission-space/ExoSim2-public). Both are
generated automatically from the code and may be out of date or inaccurate: the
documentation is the reference.

To build the documentation, install the needed packages first via `uv`:

    uv sync --extra dev,docs


### Build the html documentation <a name="build-the-html-documentation"></a>

To build the html documentation, move into the `docs` directory and run

    make html

The documentation is written in the `build/html` directory inside `docs`.
Open `index.html` to read the documentation.

### Build the pdf documentation  <a name="build-the-pdf-documentation"></a>

To build the pdf, move into the `docs` directory and run

    make latexpdf

The documentation is written in the `build/latex` directory inside `docs`.
Open `exosim2.pdf` to read the documentation.

Here we use `pdflatex`. If you have another compiler for LaTeX, please refer to [sphinx documentation](https://www.sphinx-doc.org/en/master/usage/configuration.html#latex-options).

## Agentic support for AI assistants

ExoSim 2 includes repository-local guidance for LLM and coding-agent tools. These files help assistants to answer questions, choose the correct pipeline and set up the parameters from the local evidence, instead of guessing scientific defaults.

The support includes:

- `AGENTS.md`: the canonical shared guide ([agents.md](https://agents.md) standard), for any repository-aware agent.
- `docs/ai-agents/codebase-map.md`: source, documentation, examples and validation map.
- `docs/ai-agents/parameter-setup-guide.md`: XML/YAML parameter setup workflow, including `__ConfigPath__`, `<config>` includes and unit handling.
- `docs/ai-agents/agent-playbooks.md`: reusable roles for parameter setup, pipeline selection, scientific review and developer maintenance.

The rendered documentation page is `docs/source/agentic_support.rst`.

### MCP server integration

ExoSim 2 provides an optional Model Context Protocol (MCP) server that lets an MCP-compatible AI client interact with ExoSim in a controlled way. Through it, the client can ask questions about ExoSim and get answers from its documentation and source code instead of guessing, validate configuration files, run simulation pipelines, inspect output files and get customisation guidance.

Note that the MCP server is only a wrapper around the existing ExoSim APIs, made for AI tools. It does not add new scientific features to ExoSim.

To install it we don't need a checkout, because the wheel already ships the documentation, examples and reference configurations the server answers from:

    pip install "exosim[mcp]"

Start the server:

    exosim-mcp

With execution enabled, the server runs ExoSim recipes and configuration-referenced Python tasks on your machine. If you only want a server that answers questions and validates configurations, use `exosim-mcp --no-exec`. The HTTP/SSE transports (`--transport http|sse`) have no authentication and bind to `127.0.0.1` by default. Semantic search is optional: `pip install "exosim[mcp,mcp-embeddings]"` and `EXOSIM_MCP_RETRIEVAL=hybrid`.

See `docs/source/user/mcp.rst` for client setup, the available tools, the safety model and the known limits.

## How to contribute <a name="how-to-contribute"></a>

You can contribute to ExoSim 2 by reporting bugs, suggesting new features, or contributing to the code itself. If you want to contribute to the code, please follow the steps described in the documentation under `Developer guide/Contributing guidelines`.

## How to cite

If you use ExoSim 2 in your research, please cite the following paper:

[Mugnai, L.V., Bocchieri, A., Pascale, E. et al. ExoSim 2: the new exoplanet observation simulator applied to the Ariel space mission. Exp Astron 59, 9 (2025).](https://link.springer.com/article/10.1007/s10686-024-09976-2)

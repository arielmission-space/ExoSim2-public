"""
Unit tests for ExoSim tools base functionality.

This module contains tests for the base ExoSimTool class and its common
functionality used across all calibration and analysis tools.
"""

import os
from collections import OrderedDict

import astropy.units as u
import pytest

from exosim.tasks.load import LoadOptions
from exosim.tools import ReadoutSchemeCalculator
from exosim.tools.exosim_tool import ExoSimTool


@pytest.fixture
def tools_file(tmp_path):
    """Fixture to provide a tools configuration file for testing."""
    # Create a minimal tools configuration file for testing
    tools_config = os.path.join(tmp_path, "test_tools_config.xml")
    with open(tools_config, "w") as f:
        f.write(
            '<?xml version="1.0"?>\n<root>\n<test_tool>test_value</test_tool>\n<channel>\n<value>TestChannel</value>\n</channel>\n</root>\n'
        )
    return tools_config


@pytest.fixture(scope="module")
def photometer_focal_plane(tmp_path_factory, project_root):
    """A focal plane of the example Photometer alone, made for this module."""
    from exosim.recipes import CreateFocalPlane

    examples = str(project_root / "examples")
    config = LoadOptions()(
        filename=os.path.join(examples, "main_example.xml"), config_path=examples
    )
    channels = config["payload"]["channel"]
    config["payload"]["channel"] = OrderedDict(Photometer=channels["Photometer"])
    out = str(tmp_path_factory.mktemp("tools") / "photometer_fp.h5")
    CreateFocalPlane(config, out)
    return out


class TestExoSimTools:
    """Test suite for the base ExoSimTool class functionality."""

    def test_attr(self, tools_file):
        """Test that ExoSimTool has required attributes after initialization."""
        exotools = ExoSimTool(tools_file)
        assert hasattr(exotools, "options")


class TestReadoutSchemeCalculator:
    """Test suite for the ReadoutSchemeCalculator tool."""

    @pytest.mark.slow
    def test_read_out(self, test_data_dir, photometer_focal_plane):
        """The readout scheme of the example Photometer, from its own focal plane."""
        options = LoadOptions()(
            filename=os.path.join(test_data_dir, "tools_input_example.xml")
        )
        options["channel"] = OrderedDict(Photometer=options["channel"]["Photometer"])

        results = ReadoutSchemeCalculator(options, photometer_focal_plane).results

        assert list(results) == ["Photometer"]
        scheme = results["Photometer"]
        # a ramp needs at least two groups to measure a slope
        assert scheme["n_groups"] >= 2
        assert scheme["n_NRDs_per_group"] >= 1
        assert scheme["exposure_time"].unit == u.s
        assert scheme["exposure_time"].value > 0

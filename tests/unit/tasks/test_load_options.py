"""
Unit tests for configuration loading functionality.

This module contains tests for loading and parsing ExoSim configuration files,
including payload XML files and configuration path handling.
"""

import os

import astropy.units as u
import pytest

from exosim.tasks.load.load_options import LoadOptions


@pytest.fixture
def create_payload_file(example_dir, tmp_path):
    """
    Fixture to create a temporary payload file for testing.

    Parameters
    ----------
    example_dir : str
        Directory containing example configuration files
    tmp_path : pathlib.Path
        folder of this test, for the payload file

    Yields
    ------
    callable
        Function that creates a payload file with specified source path
    """
    payload_file_path = os.path.join(example_dir, "main_example.xml")
    tmp_file_path = os.path.join(tmp_path, "payload_test.xml")

    def _create_payload_file(source):
        """
        Create a payload file with modified ConfigPath.

        Parameters
        ----------
        source : str
            Path to use as the new ConfigPath value

        Returns
        -------
        str
            Path to the created temporary payload file
        """
        new_config_path = f"    <ConfigPath> {source}\n"
        import contextlib

        # Clean up any existing temporary file
        with contextlib.suppress(OSError):
            os.remove(tmp_file_path)

        # Create new payload file with modified ConfigPath
        with open(tmp_file_path, "w+") as new_file, open(payload_file_path) as old_file:
            for line in old_file:
                if "<ConfigPath>" in line:
                    new_file.write(new_config_path)
                else:
                    new_file.write(line)
        return tmp_file_path

    yield _create_payload_file

    # Cleanup after test
    if os.path.exists(tmp_file_path):
        os.remove(tmp_file_path)


def test_load_options(create_payload_file, example_dir):
    """
    Test loading configuration options from a payload file.

    This test verifies that the LoadOptions task can successfully load
    and parse a configuration file, returning a valid configuration object.

    Parameters
    ----------
    create_payload_file : callable
        Fixture function to create test payload files
    example_dir : str
        Directory containing example configuration files
    """
    # Initialize the LoadOptions task
    load_option = LoadOptions()

    # Create a test payload file pointing to the example directory
    payload_file_path = create_payload_file(source=example_dir)

    # Load the configuration from the payload file
    config = load_option(filename=payload_file_path)

    # Verify that a configuration was successfully loaded
    assert config is not None

    # Additional verification that the config object has expected structure
    # (These checks depend on the structure of the example configuration)
    assert hasattr(config, "keys") or hasattr(config, "__getitem__")


class TestLoadOptionsFormats:
    """YAML loading and format checks."""

    def test_yaml_config_is_parsed(self, tmp_path):
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text(
            "wl_min:\n"
            "  value: 1.0\n"
            "  unit: micron\n"
            "logbin:\n"
            "  value: 6000\n"
            "name:\n"
            "  value: hello\n"
        )
        out = LoadOptions()(filename=str(cfg))
        # the same shape as the XML loader gives
        assert out["wl_min"].to_value("micron") == 1.0
        assert out["logbin"] == 6000
        assert out["name"] == "hello"

    def test_yaml_dimensionless_unit(self, tmp_path):
        cfg = tmp_path / "d.yaml"
        cfg.write_text("x:\n  value: 3\n  unit: dimensionless\n")
        out = LoadOptions()(filename=str(cfg))
        assert out["x"] == 3

    def test_yaml_unit_order_does_not_matter(self, tmp_path):
        first = tmp_path / "a.yaml"
        first.write_text("x:\n  value: 2.5\n  unit: micron\n")
        second = tmp_path / "b.yaml"
        second.write_text("x:\n  unit: micron\n  value: 2.5\n")
        assert LoadOptions()(filename=str(first))["x"] == 2.5 * u.um
        assert LoadOptions()(filename=str(second))["x"] == 2.5 * u.um

    def test_yaml_gives_the_same_options_as_xml(self, tmp_path):
        (tmp_path / "t.csv").write_text("a,b\n1,2\n3,4\n")
        (tmp_path / "ch.xml").write_text("<root><type>photometer</type></root>")
        (tmp_path / "cfg.xml").write_text(
            f"""<root>
    <ConfigPath>{tmp_path}<comment>main folder</comment></ConfigPath>
    <wl_min unit="micron">0.5</wl_min>
    <flag>True</flag>
    <thing>
        <datafile>__ConfigPath__/t.csv</datafile>
        <path>__ConfigPath__/x</path>
    </thing>
    <channel> Photometer
        <config>__ConfigPath__/ch.xml</config>
    </channel>
    <channel> Spectrometer
        <config>__ConfigPath__/ch.xml</config>
    </channel>
</root>"""
        )
        (tmp_path / "cfg.yaml").write_text(
            f"""ConfigPath:
  value: {tmp_path}
  comment: main folder
wl_min:
  value: 0.5
  unit: micron
flag: true
thing:
  datafile: __ConfigPath__/t.csv
  path: __ConfigPath__/x
channel:
  - value: Photometer
    config: __ConfigPath__/ch.xml
  - value: Spectrometer
    config: __ConfigPath__/ch.xml
"""
        )
        xml = LoadOptions()(filename=str(tmp_path / "cfg.xml"))
        yml = LoadOptions()(filename=str(tmp_path / "cfg.yaml"))

        assert yml["ConfigPath"] == xml["ConfigPath"]
        assert yml["wl_min"] == xml["wl_min"] == 0.5 * u.um
        assert yml["flag"] is xml["flag"] is True
        assert yml["thing"]["path"] == xml["thing"]["path"] == f"{tmp_path}/x"
        assert list(yml["thing"]["data"]["b"]) == list(xml["thing"]["data"]["b"])
        assert list(yml["channel"]) == list(xml["channel"])
        assert list(yml["channel"]) == ["Photometer", "Spectrometer"]
        assert yml["channel"]["Photometer"]["type"] == "photometer"

    def test_yaml_top_level_must_be_a_mapping(self, tmp_path):
        bad = tmp_path / "list.yaml"
        bad.write_text("- a\n- b\n")
        with pytest.raises(OSError, match="Error parsing"):
            LoadOptions()(filename=str(bad))

    def test_wrong_extension_raises(self, tmp_path):
        bad = tmp_path / "cfg.txt"
        bad.write_text("nope")
        with pytest.raises(OSError, match="XML or YAML"):
            LoadOptions()(filename=str(bad))

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            LoadOptions()(filename=str(tmp_path / "absent.xml"))

    def test_malformed_yaml_raises(self, tmp_path):
        bad = tmp_path / "broken.yaml"
        bad.write_text("root:\n  - [unbalanced\n")
        with pytest.raises(OSError, match="Error parsing"):
            LoadOptions()(filename=str(bad))

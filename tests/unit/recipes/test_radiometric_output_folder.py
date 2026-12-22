"""RadiometricModel writes next to its output file, whatever the path given."""

from unittest.mock import patch

import pytest

from exosim.recipes.radiometric_model import RadiometricModel


def _start(output_file, plot):
    options = {"payload": {}, "sky": {"source": {"targetlist_filepath": "x"}}}
    # only the start of the recipe is run: the target list pipeline is skipped
    with (
        patch.object(RadiometricModel, "_initialize_grids_and_pointing"),
        patch.object(RadiometricModel, "target_list_pipeline"),
    ):
        return RadiometricModel(
            options_file=options, output_file=output_file, plot=plot
        )


@pytest.mark.parametrize("plot", [False, True])
def test_output_file_without_folder(tmp_path, monkeypatch, plot):
    monkeypatch.chdir(tmp_path)
    model = _start("radiometric.h5", plot)
    assert model.out_folder == str(tmp_path)
    assert model.plot_folder == str(tmp_path / "plots")
    # the plot folder is made only when plots are asked for
    assert (tmp_path / "plots").is_dir() is plot


def test_output_file_in_a_folder(tmp_path):
    model = _start(str(tmp_path / "run" / "radiometric.h5"), plot=True)
    assert model.out_folder == str(tmp_path / "run")
    assert (tmp_path / "run" / "plots").is_dir()

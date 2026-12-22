"""
Integration tests for ExoSim recipes and plotters.

The whole pipeline runs on the test payload, from the focal plane to the NDRs,
and every plotter draws from its real output: the other plotter tests use
synthetic files or mocks. Each test takes a few minutes, so both are marked
``slow``; ``nox -s test_fast`` leaves them out.
"""

import gc
import os

import h5py
import pytest

import exosim.plots as plots
import exosim.recipes as recipes
from exosim.log import disable_logging

disable_logging()


@pytest.fixture
def clean_test_environment(tmp_path):
    """A folder of its own for the products of each test, with a plots folder."""
    plots_folder = tmp_path / "plots"
    plots_folder.mkdir()
    yield str(plots_folder)

    # Release any HDF5 file handles before pytest removes the folder
    gc.collect()
    for obj in gc.get_objects():
        try:
            if isinstance(obj, h5py.File):
                obj.close()
        except Exception:
            pass


def _run_pipeline_and_plot(config, folder, plots_folder):
    """Run the four recipes on ``config`` and every plotter on their output."""
    fp = os.path.join(folder, "fp.h5")
    se = os.path.join(folder, "se.h5")
    ndr = os.path.join(folder, "ndr.h5")

    recipes.CreateFocalPlane(config, fp)
    recipes.RadiometricModel(config, fp)
    recipes.CreateSubExposures(input_file=fp, output_file=se, options_file=config)
    recipes.CreateNDRs(input_file=se, output_file=ndr, options_file=config)

    focal_plane_plotter = plots.FocalPlanePlotter(input=fp)
    focal_plane_plotter.plot_focal_plane(time_step=0)
    focal_plane_plotter.save_fig(os.path.join(plots_folder, "focal_plane.png"))
    focal_plane_plotter.plot_efficiency()
    focal_plane_plotter.save_fig(os.path.join(plots_folder, "efficiency.png"))

    radiometric_plotter = plots.RadiometricPlotter(input=fp)
    radiometric_plotter.plot_table(contribs=False)
    radiometric_plotter.save_fig(os.path.join(plots_folder, "radiometric.png"))
    radiometric_plotter.plot_apertures()
    radiometric_plotter.save_fig(os.path.join(plots_folder, "apertures.png"))

    plots.SubExposuresPlotter(input=se).plot(plots_folder)
    plots.NDRsPlotter(input=ndr).plot(plots_folder)

    with h5py.File(fp, "r") as f:
        return sorted(f["channels"].keys())


def _assert_figures(plots_folder, channels):
    names = set(os.listdir(plots_folder))
    for name in ("focal_plane.png", "efficiency.png", "radiometric.png"):
        assert name in names
    assert any(n.startswith("apertures") for n in names)
    for ch in channels:
        assert f"{ch}_se_0.png" in names
        assert f"{ch}_ndrs_0.png" in names
    for name in names:
        with open(os.path.join(plots_folder, name), "rb") as png:
            assert png.read(8) == b"\x89PNG\r\n\x1a\n", name


@pytest.mark.slow
@pytest.mark.integration
def test_recipes_plotters_full_workflow(clean_test_environment, prepare_inputs_fixture):
    """Both channels: every recipe and every plotter on the real output."""
    plots_folder = clean_test_environment
    channels = _run_pipeline_and_plot(
        prepare_inputs_fixture(), os.path.dirname(plots_folder), plots_folder
    )
    assert len(channels) == 2
    _assert_figures(plots_folder, channels)


@pytest.mark.slow
@pytest.mark.integration
def test_recipes_plotters_single_channel_workflow(
    clean_test_environment, prepare_inputs_fixture
):
    """The single-channel payload: every recipe and every plotter."""
    plots_folder = clean_test_environment
    channels = _run_pipeline_and_plot(
        prepare_inputs_fixture(single=True), os.path.dirname(plots_folder), plots_folder
    )
    assert len(channels) == 1
    _assert_figures(plots_folder, channels)

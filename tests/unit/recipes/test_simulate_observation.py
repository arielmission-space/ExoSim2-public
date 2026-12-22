"""
Behavioural test for the SimulateObservation orchestrator: it chains the four
recipes and, when a plots directory is given, the four plotters. The recipes and
plotters are mocked so the test is fast; it checks the wiring, the RunConfig
side effects, and the temp-file cleanup.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from exosim.recipes.simulate_observation import SimulateObservation
from exosim.utils import RunConfig


@pytest.fixture(autouse=True)
def _restore_run_config():
    n_job, seed = RunConfig.n_job, RunConfig.random_seed
    yield
    RunConfig.n_job, RunConfig.random_seed = n_job, seed


def test_init_applies_run_config_and_creates_plot_dir(tmp_path):
    plots = tmp_path / "plots"
    obs = SimulateObservation(
        options_file="cfg.xml",
        output_file=str(tmp_path / "out.h5"),
        plots_dir=str(plots),
        n_job=1,
        random_seed=7,
    )
    assert plots.is_dir()
    assert RunConfig.random_seed == 7
    assert obs.output_file.endswith("out.h5")


def test_main_chains_recipes_and_plotters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    mod = "exosim.recipes.simulate_observation"
    with (
        patch(f"{mod}.CreateFocalPlane") as fp,
        patch(f"{mod}.RadiometricModel") as rm,
        patch(f"{mod}.CreateSubExposures") as se,
        patch(f"{mod}.CreateNDRs") as ndr,
        patch("exosim.plots.products.FocalPlanePlotter", return_value=MagicMock()),
        patch("exosim.plots.products.RadiometricPlotter", return_value=MagicMock()),
        patch("exosim.plots.products.SubExposuresPlotter", return_value=MagicMock()),
        patch("exosim.plots.products.NDRsPlotter", return_value=MagicMock()),
    ):
        obs = SimulateObservation(
            options_file="cfg.xml",
            output_file=str(tmp_path / "out.h5"),
            plots_dir=str(tmp_path / "plots"),
        )
        obs.main()

    fp.assert_called_once()
    rm.assert_called_once()
    se.assert_called_once()
    ndr.assert_called_once()


def test_main_without_plots_skips_the_plotters(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    mod = "exosim.recipes.simulate_observation"
    with (
        patch(f"{mod}.CreateFocalPlane"),
        patch(f"{mod}.RadiometricModel"),
        patch(f"{mod}.CreateSubExposures"),
        patch(f"{mod}.CreateNDRs"),
        patch("exosim.plots.products.FocalPlanePlotter") as fpp,
    ):
        SimulateObservation(
            options_file="cfg.xml", output_file=str(tmp_path / "out.h5")
        ).main()
    fpp.assert_not_called()


def _mocked_recipes(mod="exosim.recipes.simulate_observation"):
    return (
        patch(f"{mod}.CreateFocalPlane"),
        patch(f"{mod}.RadiometricModel"),
        patch(f"{mod}.CreateSubExposures"),
        patch(f"{mod}.CreateNDRs"),
    )


def test_intermediate_files_go_next_to_the_output(tmp_path, monkeypatch):
    """The focal plane and sub-exposure files are written in a temporary folder
    beside the output, removed at the end; files in the current folder that
    happen to have the old names are left alone."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    (workdir / "test_common.h5").write_text("user data")
    (workdir / "test_se.h5").write_text("user data")
    out_dir = tmp_path / "results"
    out_dir.mkdir()

    fp_p, rm_p, se_p, ndr_p = _mocked_recipes()
    with fp_p as fp, rm_p, se_p as se, ndr_p as ndr:
        SimulateObservation(
            options_file="cfg.xml", output_file=str(out_dir / "out.h5")
        ).main()

    fp_file = fp.call_args.args[1]
    se_file = se.call_args.kwargs["output_file"]
    assert ndr.call_args.kwargs["input_file"] == se_file
    assert ndr.call_args.kwargs["output_file"] == str(out_dir / "out.h5")
    for name in (fp_file, se_file):
        assert os.path.dirname(os.path.dirname(name)) == str(out_dir)
    assert sorted(p.name for p in out_dir.iterdir()) == []
    assert (workdir / "test_common.h5").read_text() == "user data"
    assert (workdir / "test_se.h5").read_text() == "user data"


def test_intermediate_files_removed_when_a_recipe_fails(tmp_path):
    fp_p, rm_p, se_p, ndr_p = _mocked_recipes()
    with fp_p, rm_p, se_p as se, ndr_p:
        se.side_effect = RuntimeError("sub-exposures failed")
        with pytest.raises(RuntimeError, match="sub-exposures failed"):
            SimulateObservation(
                options_file="cfg.xml", output_file=str(tmp_path / "out.h5")
            ).main()
    assert list(tmp_path.iterdir()) == []

"""A target list with ``slim_output`` writes every target, and its figures
are closed once saved.

Pruning used to compact the file inside the target loop, which closed it:
the second target then failed with ``AttributeError``.
"""

import os

import h5py
import matplotlib.pyplot as plt
import pytest

import exosim.recipes as recipes
from exosim.tasks.load import LoadOptions


@pytest.mark.slow
def test_slim_output_keeps_all_targets(project_root, tmp_path, monkeypatch):
    examples = os.path.abspath(os.path.join(project_root, "examples"))
    config = LoadOptions()(
        filename=os.path.join(examples, "radiometric", "main_radiometric.xml"),
        config_path=examples,
    )
    output = tmp_path / "slim.h5"
    monkeypatch.chdir(tmp_path)  # the figures go beside the output
    plt.close("all")
    recipes.RadiometricModel(
        options_file=config, output_file=str(output), slim_output=True, plot=True
    )
    # one table and one apertures figure per target, plus the efficiency
    assert len(list((tmp_path).rglob("*.png"))) >= 7
    assert plt.get_fignums() == []
    with h5py.File(output, "r") as f:
        assert sorted(f["targets"]) == ["GJ 1214", "HD 209458", "HD 219134"]
        assert sorted(f["radiometric"]) == ["GJ 1214", "HD 209458", "HD 219134"]

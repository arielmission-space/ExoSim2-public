"""The recipes use the random_seed of the main configuration file."""

from unittest.mock import patch

import pytest

from exosim.recipes.create_focal_plane import CreateFocalPlane
from exosim.utils import RunConfig


@pytest.fixture
def fresh_seed():
    """Start as a session where nobody chose the seed, and restore it after."""
    saved = (RunConfig._random_seed, RunConfig._seed_is_explicit)
    RunConfig._set_seed(12345)
    RunConfig._seed_is_explicit = False
    yield
    RunConfig._set_seed(saved[0])
    RunConfig._seed_is_explicit = saved[1]


def _run_focal_plane_preamble(options):
    # only the start of the recipe is run: the simulation itself is skipped
    with (
        patch.object(CreateFocalPlane, "_initialize_grids_and_pointing"),
        patch.object(CreateFocalPlane, "standard_run"),
        patch("exosim.recipes.create_focal_plane.SetOutput"),
    ):
        CreateFocalPlane(options_file=options, output_file=None)


def test_recipe_applies_the_configuration_seed(fresh_seed):
    _run_focal_plane_preamble({"payload": {}, "random_seed": 5})
    assert RunConfig.random_seed == 5


def test_recipe_keeps_an_explicit_seed(fresh_seed):
    RunConfig.random_seed = 9
    _run_focal_plane_preamble({"payload": {}, "random_seed": 5})
    assert RunConfig.random_seed == 9


def test_recipe_without_seed_keeps_the_session_seed(fresh_seed):
    _run_focal_plane_preamble({"payload": {}})
    assert RunConfig.random_seed == 12345

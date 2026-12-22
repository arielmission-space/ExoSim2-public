"""CreateSubExposures: when the QE map and the foregrounds are used."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import astropy.units as u
import pytest

import exosim.log as log
from exosim.recipes.create_sub_exposures import CreateSubExposures

MODULE = "exosim.recipes.create_sub_exposures"


@pytest.fixture
def recipe():
    # only the two helpers are tested: the pipeline in __init__ is not run
    rec = CreateSubExposures.__new__(CreateSubExposures)
    log.Logger.__init__(rec)
    return rec


FP = SimpleNamespace(time=[0.0, 1.0], time_units=u.s)


@pytest.mark.parametrize(
    ("detector", "expected"),
    [
        ({}, True),
        ({"add_foregrounds_to_se": True}, True),
        ({"add_foregrounds_to_se": False}, False),
    ],
)
def test_foregrounds_default_to_added(recipe, detector, expected):
    assert recipe._wants_foregrounds({"detector": detector}) is expected


def test_no_qe_map_leaves_the_sub_exposures(recipe):
    se = object()
    with patch(f"{MODULE}.LoadQeMap") as load:
        assert recipe._apply_qe_map(se, {"detector": {}}, FP, None) is se
    load.assert_not_called()


def test_qe_map_from_filename_is_applied(recipe):
    se, qe_map, applied = object(), object(), object()
    loader = MagicMock(return_value=qe_map)
    with (
        patch(f"{MODULE}.LoadQeMap", return_value=loader),
        patch(f"{MODULE}.ApplyQeMap") as apply_cls,
    ):
        apply_cls.return_value.return_value = applied
        out = recipe._apply_qe_map(
            se, {"detector": {"qe_map_filename": "qe.h5"}}, FP, "grp"
        )
    assert out is applied
    apply_cls.return_value.assert_called_once_with(subexposures=se, qe_map=qe_map)


def test_error_in_the_qe_map_task_is_not_hidden(recipe):
    # e.g. the channel is missing from the QE file: before, this was logged as
    # "no map" and the QE step was skipped
    loader = MagicMock(side_effect=KeyError("Photometer"))
    with (
        patch(f"{MODULE}.LoadQeMap", return_value=loader),
        pytest.raises(KeyError, match="Photometer"),
    ):
        recipe._apply_qe_map(
            object(), {"detector": {"qe_map_filename": "qe.h5"}}, FP, "grp"
        )

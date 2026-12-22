"""EXOSIM_LOG_LEVEL sets the log level when exosim is imported."""

import logging
import os
import subprocess
import sys

import pytest

import exosim
from exosim.log import level_from_environment

# the source under test, also when exosim is installed from another folder
SRC = os.path.dirname(os.path.dirname(os.path.abspath(exosim.__file__)))

PROBE = (
    "import logging, exosim, exosim.log as log; "
    "print(logging.getLogger('exosim').getEffectiveLevel(), log.debug_enabled())"
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("WARNING", "30 False"), ("DEBUG", "10 True"), (None, "20 False")],
    ids=["warning", "debug", "unset"],
)
def test_import_uses_the_environment_level(value, expected):
    env = dict(os.environ)
    env.pop("EXOSIM_LOG_LEVEL", None)
    if value is not None:
        env["EXOSIM_LOG_LEVEL"] = value
    env["PYTHONPATH"] = os.pathsep.join([SRC, env.get("PYTHONPATH", "")])
    out = subprocess.run(
        [sys.executable, "-c", PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("warning", logging.WARNING),
        ("TASK", 15),
        ("15", 15),
        ("nonsense", logging.INFO),
    ],
)
def test_level_from_environment(monkeypatch, value, expected):
    monkeypatch.setenv("EXOSIM_LOG_LEVEL", value)
    assert level_from_environment() == expected

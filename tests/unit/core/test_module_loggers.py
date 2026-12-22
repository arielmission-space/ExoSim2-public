"""Modules without a class log through the ExoSim logger, so their messages
reach the ExoSim log file like those of the tasks."""

import importlib
import logging

import pytest

from exosim.log import add_log_file, set_log_level


@pytest.mark.parametrize(
    "module",
    [
        "exosim.utils.psf",
        "exosim.utils.focal_plane_locations",
        "exosim.tasks.instrument.load_psf_paos",
        "exosim.tasks.sed.download_sed",
    ],
)
def test_module_messages_reach_the_log_file(module, tmp_path):
    log_file = tmp_path / "exosim.log"
    add_log_file(log_file, reset=True)
    set_log_level(logging.INFO)
    try:
        importlib.import_module(module).logger.info(f"message from {module}")
        assert f"message from {module}" in log_file.read_text()
    finally:
        from exosim.log.structlog_config import close_log_files

        close_log_files()
        root = logging.getLogger()
        for handler in root.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                root.removeHandler(handler)
                handler.close()

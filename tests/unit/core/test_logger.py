"""
Unit tests for the ExoSim logging system.

Tests the Logger class and related logging utilities.
"""

import logging
import os

from exosim.log import Logger, add_log_file, set_log_level


class TestLoggerExample(Logger):
    """Test logger class for testing logger functionality."""

    def __init__(self):
        super().__init__()

    def log_all_levels(self):
        """Log messages at all levels for testing."""
        self.info("info")
        self.debug("debug")
        self.warning("warning")
        self.critical("critical")
        self.error("error")
        self.trace("trace")
        self.announce("announce")
        self.graphics("graphics")


class TestLoggerFunctionality:
    """Test logging system functionality."""

    def test_all_log_levels_captured(self, capsys):
        """Test that all log levels are properly captured and formatted."""

        logger = TestLoggerExample()
        logger.log_all_levels()

        # Check that all log messages are captured in stdout
        # The new structlog system outputs to stdout
        captured = capsys.readouterr()
        log_text = captured.out.lower()

        # Check for presence of each log level message
        assert "info" in log_text
        assert "warning" in log_text
        assert "error" in log_text
        assert "critical" in log_text

    def test_log_file_creation_and_cleanup(self, test_data_dir):
        """Test log file creation and management."""
        log_file_path = os.path.join(test_data_dir, "test_exosim.log")

        # Ensure test data directory exists
        os.makedirs(test_data_dir, exist_ok=True)

        # Add log file and configure debug level
        add_log_file(log_file_path, reset=True)
        set_log_level(logging.DEBUG, log_id=1)

        # Create logger instance (which should log to file)
        logger = TestLoggerExample()
        logger.info("Test log message")

        # Verify file was created and contains content
        assert os.path.exists(log_file_path)

        # Clean up
        if os.path.exists(log_file_path):
            os.remove(log_file_path)


class TestLogFileContent:
    """The log file must contain the structlog messages, not only exist."""

    def teardown_method(self):
        from exosim.log.structlog_config import close_log_files

        close_log_files()
        root = logging.getLogger()
        for handler in root.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                root.removeHandler(handler)
                handler.close()

    def test_configure_logging_writes_messages_to_file(self, tmp_path):
        from exosim.log import ExoSimLogger, configure_logging

        log = tmp_path / "sub" / "run.log"
        configure_logging(log_level="INFO", log_file=str(log), development=True)
        ExoSimLogger("arielrad").info("message for the file")
        text = log.read_text()
        assert "message for the file" in text
        assert "\x1b[" not in text  # no colour codes in the file

    def test_add_log_file_writes_task_messages(self, tmp_path):
        log = tmp_path / "task.log"
        add_log_file(str(log), reset=True)
        TestLoggerExample().info("task message")
        assert "task message" in log.read_text()

    def test_same_file_added_twice_gets_each_line_once(self, tmp_path):
        from exosim.log import ExoSimLogger

        log = tmp_path / "twice.log"
        add_log_file(str(log), reset=True)
        add_log_file(str(log))
        ExoSimLogger("exosim").info("only once")
        assert log.read_text().count("only once") == 1

    def test_reset_stops_writing_to_old_file(self, tmp_path):
        from exosim.log import ExoSimLogger

        old, new = tmp_path / "old.log", tmp_path / "new.log"
        add_log_file(str(old), reset=True)
        add_log_file(str(new), reset=True)
        ExoSimLogger("exosim").info("after reset")
        assert "after reset" not in old.read_text()
        assert "after reset" in new.read_text()

    def test_loggers_stay_picklable_with_a_log_file(self, tmp_path):
        """Tasks are sent to worker processes by pickling; a log file must not
        make their loggers unpicklable (structlog only pickles loggers that
        write to stdout or stderr)."""
        import pickle

        import structlog

        add_log_file(str(tmp_path / "pickle.log"), reset=True)
        bound = structlog.get_logger("exosim")
        task_logger = TestLoggerExample()
        pickle.loads(pickle.dumps(bound.bind()))
        pickle.loads(pickle.dumps(task_logger))

    def test_reconfiguring_the_same_file_keeps_the_stdlib_handler(self, tmp_path):
        """configure_structlog drops the root handlers; configuring the same
        file again must attach the standard-library handler again, so records
        of other libraries still reach the file."""
        from exosim.log import configure_logging

        log = tmp_path / "again.log"
        configure_logging(log_level="INFO", log_file=str(log))
        configure_logging(log_level="INFO", log_file=str(log))
        logging.getLogger("otherlib").warning("stdlib record")
        assert "stdlib record" in log.read_text()

    def test_unwritable_log_file_does_not_stop_logging(self, tmp_path):
        """A log file that raises OSError on write is dropped, and logging
        goes on instead of raising into the simulation."""
        from exosim.log import (
            ExoSimLogger,
            structlog_config as sc,
        )

        add_log_file(str(tmp_path / "ok.log"), reset=True)

        class Broken:
            closed = False
            name = "broken"

            def write(self, text):
                raise OSError("disk full")

            def flush(self):
                pass

        broken = Broken()
        sc._log_files.append(broken)
        ExoSimLogger("exosim").info("still logged")  # must not raise
        assert broken not in sc._log_files
        assert "still logged" in (tmp_path / "ok.log").read_text()

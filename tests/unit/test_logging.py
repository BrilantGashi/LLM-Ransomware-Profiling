"""
Unit tests for the logging configuration.

config/logging_config.yaml and src/pipeline/logging_setup.py.
Run: pytest tests/unit/test_logging.py -v
"""

import logging
import logging.config
from pathlib import Path

import pytest
import yaml

from generative_ai_project.src.pipeline.logging_setup import setup_logging


CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "generative_ai_project" / "config" / "logging_config.yaml"
)


@pytest.fixture(scope="module")
def logging_config():
    """Load and return logging configuration."""
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def restore_logging(logging_config):
    """Close the handlers added by a test and restore the previous setup."""
    names = [None, *logging_config['loggers']]
    before = {
        name: (logging.getLogger(name).handlers[:], logging.getLogger(name).level,
               logging.getLogger(name).propagate)
        for name in names
    }
    yield
    for name, (handlers, level, propagate) in before.items():
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            if handler not in handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture
def log_directory(logging_config, restore_logging, tmp_path, monkeypatch):
    """Apply the configuration in a temporary folder and return its logs/ folder."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    logging.config.dictConfig(logging_config)
    return log_dir


def read_log(log_directory, name):
    return (log_directory / name).read_text(encoding="utf-8")


class TestLoggingConfiguration:
    """Test suite for logging configuration validation."""

    def test_config_has_required_keys(self, logging_config):
        """Test that configuration contains required keys."""
        assert logging_config['version'] == 1
        for key in ['handlers', 'loggers', 'formatters', 'root']:
            assert key in logging_config, f"Missing required key: {key}"

    def test_handlers_defined(self, logging_config):
        """Test that there are a console handler and at least one file handler."""
        handlers = logging_config['handlers']
        assert 'console' in handlers
        assert any(handler['class'].endswith('FileHandler') for handler in handlers.values())

    def test_loggers_defined(self, logging_config):
        """Test that loggers are properly defined."""
        for logger_name in ['RansomPipeline', 'LLMClient', 'ErrorHandler']:
            assert logger_name in logging_config['loggers'], f"Logger '{logger_name}' not defined"

    def test_existing_loggers_stay_enabled(self, log_directory):
        """Test that loading the configuration does not silence the other loggers."""
        logger = logging.getLogger("ChunkSynthesizer")
        assert logger.disabled is False


class TestLogLevels:
    """Test where the messages of each level are written."""

    def test_debug_level(self, log_directory):
        """Test that DEBUG messages of the pipeline are left out."""
        logging.getLogger("RansomPipeline").debug("Test debug message")
        assert "Test debug message" not in read_log(log_directory, "project.log")

    def test_info_level(self, log_directory, capsys):
        """Test that INFO messages go to the log file only."""
        logging.getLogger("RansomPipeline").info("Test info message")
        assert "Test info message" in read_log(log_directory, "project.log")
        assert "Test info message" not in capsys.readouterr().out

    def test_warning_level(self, log_directory):
        """Test that WARNING messages are not in the error log."""
        logging.getLogger("RansomPipeline").warning("Test warning message")
        assert "Test warning message" in read_log(log_directory, "project.log")
        assert "Test warning message" not in read_log(log_directory, "errors.log")

    @pytest.mark.parametrize("level", ["ERROR", "CRITICAL"])
    def test_error_level(self, log_directory, level):
        """Test that ERROR and CRITICAL messages are in both logs."""
        logging.getLogger("RansomPipeline").log(getattr(logging, level), "Test error message")
        assert "Test error message" in read_log(log_directory, "project.log")
        assert f"{level} in RansomPipeline" in read_log(log_directory, "errors.log")


class TestLoggingIntegration:
    """Integration tests for logging system."""

    def test_multiple_loggers_coexist(self, log_directory):
        """Test that each logger writes to its own files."""
        logging.getLogger("RansomPipeline").info("Pipeline message")
        logging.getLogger("LLMClient").warning("Client warning")
        logging.getLogger("ErrorHandler").error("Error handler message")

        project_log = read_log(log_directory, "project.log")
        for message in ["Pipeline message", "Client warning", "Error handler message"]:
            assert message in project_log

        assert "Client warning" in read_log(log_directory, "api_errors.log")
        assert "Error handler message" not in read_log(log_directory, "api_errors.log")

    def test_logger_hierarchy(self, log_directory):
        """Test that a child logger uses the handlers of its parent."""
        logging.getLogger("RansomPipeline.SubModule").info("Child logger message")
        assert "Child logger message" in read_log(log_directory, "project.log")


class TestPipelineLogging:
    """Test the setup used by run_pipeline.py."""

    def test_everything_in_the_file_errors_on_the_console(
        self, restore_logging, tmp_path, capsys
    ):
        """Test that the console shows only the errors."""
        log_file = setup_logging(tmp_path / "logs")

        logging.getLogger("RansomPipeline").debug("A detail")
        logging.getLogger("RansomPipeline").error("A problem")

        assert log_file.parent == tmp_path / "logs"
        assert log_file.name.startswith("pipeline_")

        content = log_file.read_text(encoding="utf-8")
        assert "RansomPipeline - DEBUG - A detail" in content
        assert "RansomPipeline - ERROR - A problem" in content

        output = "".join(capsys.readouterr())
        assert "ERROR: A problem" in output
        assert "A detail" not in output

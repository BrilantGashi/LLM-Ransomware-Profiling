"""Logging setup for run_pipeline.py."""

import logging
from datetime import datetime
from pathlib import Path

from ..utils.progress import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Logging handler that prints through tqdm, so messages do not break the progress bar."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def setup_logging(log_dir: Path) -> Path:
    """
    Send all log records to a new file in log_dir, and errors to the console as well.

    Args:
        log_dir: Folder for the log file. It is created if missing.

    Returns:
        Path of the log file.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )

    console_handler = TqdmLoggingHandler()
    console_handler.setLevel(logging.ERROR)
    console_handler.setFormatter(logging.Formatter('ERROR: %(message)s'))

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return log_file

"""
Logging helper for ADU.

Provides:
- setup_logger(name, log_dir, to_file=True) -> logging.Logger
"""

import logging
import os
from typing import Optional


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def setup_logger(name: str = "adu", log_dir: Optional[str] = None, to_file: bool = True) -> logging.Logger:
    """
    Setup and return a logger.

    Args:
        name: logger name
        log_dir: directory to write log files (if None, no file logging)
        to_file: whether to write logs to a file

    Returns:
        logging.Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)5s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    # console
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # file handler
    if to_file and log_dir:
        _ensure_dir(log_dir)
        fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger

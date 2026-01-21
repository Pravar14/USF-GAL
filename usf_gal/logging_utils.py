import logging
from typing import Optional


def create_logger(name: str = "usf_gal", level: int = logging.INFO) -> logging.Logger:
    """Create a process-wide logger with a simple, readable format.

    This logger is used throughout training and active learning so that
    console output is structured and minimal.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s][%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger

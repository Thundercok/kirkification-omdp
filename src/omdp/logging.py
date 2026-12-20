"""Rich-integrated logging configuration for OMDP."""

from __future__ import annotations

import logging

from rich.console import Console
from rich.logging import RichHandler

console = Console()
err_console = Console(stderr=True)


def setup_logger(name: str = "omdp", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger backed by RichHandler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(
            console=err_console,
            show_time=True,
            show_path=False,
            rich_tracebacks=True,
            markup=False,
        )
        handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger

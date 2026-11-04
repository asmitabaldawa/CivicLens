"""Centralized logging for CivicLens.

Configures a single root logger once so every module writes consistent,
timestamped messages. The log level is controlled by the
``CIVICLENS_LOG_LEVEL`` environment variable (default ``INFO``). Call
:func:`setup_logging` at application startup; after that, modules simply do
``from utils.logging import get_logger`` and ``logger = get_logger(__name__)``.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_HANDLER_INSTALLED = False


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure the root logger and return it.

    Safe to call multiple times; subsequent calls are no-ops unless the level
    is explicitly changed.
    """
    global _HANDLER_INSTALLED
    logger = logging.getLogger("civiclens")

    if level is None:
        level = os.getenv("CIVICLENS_LOG_LEVEL", "INFO")
    try:
        logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    except AttributeError:
        logger.setLevel(logging.INFO)

    if not _HANDLER_INSTALLED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_FORMATTER)
        logger.addHandler(handler)
        _HANDLER_INSTALLED = True
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger for the given module name."""
    return logging.getLogger("civiclens").getChild(name)


__all__ = ["setup_logging", "get_logger"]

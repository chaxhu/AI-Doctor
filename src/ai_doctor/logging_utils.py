"""Logging setup shared by the CLI, the API and the UI."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def configure_logging(level: str | int | None = None) -> None:
    """Install a single stderr handler for the ``ai_doctor`` logger tree.

    Safe to call repeatedly; only the first call installs a handler.
    """
    global _CONFIGURED
    if _CONFIGURED:
        if level is not None:
            logging.getLogger("ai_doctor").setLevel(level)
        return

    if level is None:
        from ai_doctor.config import get_settings

        level = get_settings().log_level

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger("ai_doctor")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger (``ai_doctor.<name>``)."""
    return logging.getLogger(name if name.startswith("ai_doctor") else f"ai_doctor.{name}")

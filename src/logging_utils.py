"""Logging setup.  Every job also writes a job.log through a FileHandler."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(handler)


def attach_job_logger(log_path: Path, level: str = "INFO") -> logging.Logger:
    """Attach a file handler for one job, replacing any previous job handler."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("meeting_transcriber")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    for handler in list(logger.handlers):
        if getattr(handler, "_meeting_job_handler", False):
            logger.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler._meeting_job_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    return logger

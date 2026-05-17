"""Small utilities shared across pipeline steps."""

from __future__ import annotations

import logging
import os
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from claims_severity.config import REPORTS_DIR


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a console logger configured once per name."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    import time

    log = logger or get_logger("timer")
    start = time.perf_counter()
    try:
        yield
    finally:
        log.info(f"{label} done in {time.perf_counter() - start:.2f}s")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def report_path(filename: str) -> Path:
    """Return a path under the reports directory."""
    return REPORTS_DIR / filename

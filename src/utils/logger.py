"""Experiment logging: print a message and also save it to a log file.

Owner: Member 4. Logs go to experiments/logs/<run_name>.log (INTERFACES.md §9).

Usage:
    from src.utils.logger import get_logger
    log = get_logger("m4_f3_2026-12-12_smoke")
    log.info("starting training")
"""

import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "experiments" / "logs"


def get_logger(run_name, log_dir=LOG_DIR):
    """A logger that writes to the screen and to <log_dir>/<run_name>.log."""
    logger = logging.getLogger(run_name)
    logger.setLevel(logging.INFO)

    # Calling get_logger twice must not print every line twice.
    if logger.handlers:
        return logger

    line_format = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%Y-%m-%d %H:%M:%S")

    screen = logging.StreamHandler()
    screen.setFormatter(line_format)
    logger.addHandler(screen)

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = logging.FileHandler(log_dir / f"{run_name}.log", encoding="utf-8")
    log_file.setFormatter(line_format)
    logger.addHandler(log_file)

    return logger

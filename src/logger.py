"""
=============================================================================
src/logger.py — Structured Logging System
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Custom logger with experiment-specific log levels.
Writes to both console and timestamped log files.
=============================================================================
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# -----------------------------------------------------------------------------
# Custom Log Levels
# -----------------------------------------------------------------------------

EXPERIMENT_LEVEL = 25
FEDERATION_LEVEL = 26
QUANTUM_LEVEL    = 27
PRIVACY_LEVEL    = 28
METRIC_LEVEL     = 29

logging.addLevelName(EXPERIMENT_LEVEL, "EXPERIMENT")
logging.addLevelName(FEDERATION_LEVEL, "FEDERATION")
logging.addLevelName(QUANTUM_LEVEL,    "QUANTUM")
logging.addLevelName(PRIVACY_LEVEL,    "PRIVACY")
logging.addLevelName(METRIC_LEVEL,     "METRIC")


class QFLLogger(logging.Logger):
    """Extended logger with domain-specific log methods."""

    def experiment(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(EXPERIMENT_LEVEL):
            self._log(EXPERIMENT_LEVEL, msg, args, **kwargs)

    def federation(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(FEDERATION_LEVEL):
            self._log(FEDERATION_LEVEL, msg, args, **kwargs)

    def quantum(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(QUANTUM_LEVEL):
            self._log(QUANTUM_LEVEL, msg, args, **kwargs)

    def privacy(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(PRIVACY_LEVEL):
            self._log(PRIVACY_LEVEL, msg, args, **kwargs)

    def metric(self, msg: str, *args, **kwargs) -> None:
        if self.isEnabledFor(METRIC_LEVEL):
            self._log(METRIC_LEVEL, msg, args, **kwargs)


logging.setLoggerClass(QFLLogger)

# -----------------------------------------------------------------------------
# Color codes for terminal output
# -----------------------------------------------------------------------------

COLORS = {
    "DEBUG":      "\033[90m",   # dark gray
    "INFO":       "\033[0m",    # default
    "EXPERIMENT": "\033[96m",   # cyan
    "FEDERATION": "\033[94m",   # blue
    "QUANTUM":    "\033[95m",   # magenta
    "PRIVACY":    "\033[93m",   # yellow
    "METRIC":     "\033[92m",   # green
    "WARNING":    "\033[33m",   # orange
    "ERROR":      "\033[31m",   # red
    "CRITICAL":   "\033[41m",   # red background
    "RESET":      "\033[0m",
}


class ColoredFormatter(logging.Formatter):
    """Console formatter with ANSI colors."""

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        color = COLORS.get(level, COLORS["RESET"])
        reset = COLORS["RESET"]
        record.levelname = f"{color}[{level:^10}]{reset}"
        return super().format(record)


class PlainFormatter(logging.Formatter):
    """File formatter without ANSI codes."""

    def format(self, record: logging.LogRecord) -> str:
        record.levelname = f"[{record.levelname:^10}]"
        return super().format(record)


# -----------------------------------------------------------------------------
# Logger Factory
# -----------------------------------------------------------------------------

_loggers: Dict[str, QFLLogger] = {}


def get_logger(
    name: str = "qfl_ids",
    log_dir: Optional[str] = None,
    level: str = "INFO",
    experiment_tag: Optional[str] = None,
) -> QFLLogger:
    """
    Get or create a QFL logger instance.

    Args:
        name: Logger name
        log_dir: Directory to write log files (None = no file logging)
        level: Logging level string
        experiment_tag: Tag to include in log filename

    Returns:
        QFLLogger instance
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.__class__ = QFLLogger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    logger.handlers.clear()

    # On Windows the active console encoding is often cp1254/cp1252 and cannot
    # print symbols used in research logs (α, ≈, box drawing). Replace only
    # unsupported console glyphs instead of emitting logging tracebacks; the
    # UTF-8 file log retains the original text.
    console_stream = sys.stdout
    if hasattr(console_stream, "reconfigure"):
        try:
            console_stream.reconfigure(errors="replace")
        except (OSError, ValueError):
            pass
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(logging.DEBUG)
    fmt = "%(asctime)s %(levelname)s %(message)s"
    console_handler.setFormatter(ColoredFormatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(console_handler)

    # File handler
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{experiment_tag}" if experiment_tag else ""
        log_path = os.path.join(log_dir, f"run_{ts}{tag}.log")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(PlainFormatter(fmt, datefmt="%H:%M:%S"))
        logger.addHandler(file_handler)
        logger.info(f"Log file: {log_path}")

    logger.propagate = False
    _loggers[name] = logger  # type: ignore[assignment]
    return logger  # type: ignore[return-value]


# -----------------------------------------------------------------------------
# Federation Round Logger
# -----------------------------------------------------------------------------

def log_round_header(
    logger: QFLLogger,
    round_num: int,
    total_rounds: int,
    selected_clients: list,
    global_state_hash_before: str,
) -> None:
    """Print formatted federation round header."""
    sep = "-" * 70
    logger.federation(sep)
    logger.federation(
        f"[ROUND {round_num:02d}/{total_rounds:02d}]  "
        f"Selected clients: {selected_clients}"
    )
    logger.federation(f"  Global state hash BEFORE: {global_state_hash_before}")
    logger.federation(sep)


def log_round_footer(
    logger: QFLLogger,
    round_num: int,
    global_state_hash_after: str,
    global_val_macro_f1: float,
    worst_client_f1: float,
    best_client_f1: float,
    cumulative_comm_bytes: int,
    round_runtime_sec: float,
    global_state_changed: bool,
) -> None:
    """Print formatted federation round footer."""
    if not global_state_changed:
        logger.warning(
            f"WARNING: Global federated state did NOT change in round {round_num}. "
            "Federation may not be learning."
        )

    logger.federation(f"  Global state hash AFTER:  {global_state_hash_after}")
    logger.metric(f"  Global validation Macro-F1: {global_val_macro_f1:.4f}")
    logger.metric(f"  Best-client  Macro-F1:      {best_client_f1:.4f}")
    logger.metric(f"  Worst-client Macro-F1:      {worst_client_f1:.4f}")
    logger.federation(f"  Cumulative communication:   {cumulative_comm_bytes/1024:.2f} KB")
    logger.federation(f"  Round runtime:              {round_runtime_sec:.1f}s")
    logger.federation("-" * 70)


def log_client_info(
    logger: QFLLogger,
    client_id: int,
    n_samples: int,
    class_distribution: Dict[str, int],
    local_macro_f1: float,
    kernel_quality: float,
    upload_bytes: int,
    aggregation_weight: Optional[float] = None,
) -> None:
    """Print per-client information for a federation round."""
    dist_str = ", ".join(f"{k}:{v}" for k, v in class_distribution.items())
    logger.federation(
        f"  Client {client_id}: samples={n_samples}, dist=[{dist_str}]"
    )
    suffix = (f", agg_weight={aggregation_weight:.4f}"
              if aggregation_weight is not None else "")
    logger.metric(
        f"    -> local Macro-F1={local_macro_f1:.4f}, "
        f"kernel_quality={kernel_quality:.4f}, "
        f"upload={upload_bytes/1024:.2f}KB{suffix}"
    )


def compute_state_hash(state_dict: Dict[str, Any]) -> str:
    """Compute a short hash of a state dictionary for change detection."""
    try:
        state_bytes = json.dumps(state_dict, sort_keys=True, default=str).encode()
        return hashlib.md5(state_bytes).hexdigest()[:12]
    except Exception:
        return "hash_error"

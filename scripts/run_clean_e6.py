"""CLI entry point for one clean E6 analytical readout condition."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_e6_runner import run_cli


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_cli())

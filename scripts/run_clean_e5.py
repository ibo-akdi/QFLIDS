"""Command-line wrapper for the fail-closed clean E5 runner."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clean_e5_runner import run_cli

if __name__ == "__main__":
    raise SystemExit(run_cli())

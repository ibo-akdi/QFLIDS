"""CLI entrypoint for the isolated E2 Rare-Class Clean seed-42 runner."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_e2_runner import run_cli  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(run_cli())

"""CLI entry point for the isolated E1 clean-data runner."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_e1_runner import main


if __name__ == "__main__":
    raise SystemExit(main())

"""Top-level launcher script for EyeTracker Overlay."""

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eye_tracker.main import main

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Standalone runner for EXL3 + 128x128 Block-FP8 Inkling-2-Mini DWM workflows."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ablagent.adapters.exl3_blockfp8.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

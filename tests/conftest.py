"""Shared pytest configuration for the upstox-v3-backtesting offline regression suite.

Ensures `scripts/` is on `sys.path` even without `pip install -e .`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if SCRIPTS_DIR.exists() and str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

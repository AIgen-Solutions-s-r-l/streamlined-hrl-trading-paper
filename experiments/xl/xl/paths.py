"""Import paths: M1's package (experiments/m1/m1) and experiments/ (envs_real). M1 is imported,
never modified."""
from __future__ import annotations

import sys
from pathlib import Path

XL_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS = XL_DIR.parent
REPO = EXPERIMENTS.parent
M1_DIR = EXPERIMENTS / "m1"

for p in (str(EXPERIMENTS), str(M1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import sys
from pathlib import Path

# envs_real is imported as a package from experiments/; data modules from experiments/data.
HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

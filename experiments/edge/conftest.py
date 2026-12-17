import sys
from pathlib import Path

# e1 from experiments/edge; envs_real from experiments/; data modules from experiments/data.
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parent / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import os
import sys
from pathlib import Path

# do not write __pycache__ next to the archived reference code in checks/data/
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
REPO = HERE.parents[2]
ORIGINAL_SIMULATOR = REPO / "checks" / "data" / "alphapulse_market_simulator_7e29554d.py"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

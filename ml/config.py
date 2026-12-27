"""Team-specific settings. Change these when your mentor assigns your variant."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))

HORIZON_HOURS = int(os.environ.get("HORIZON_HOURS", 24))       # event horizon, operating hours
N_MACHINES = int(os.environ.get("N_MACHINES", 14))             # simulated machine population
N_DAYS = int(os.environ.get("N_DAYS", 424))        # end date picked so the demo shows active alerts
SEED = int(os.environ.get("SEED", 42))
HELD_OUT_MACHINES = 2            # never used for training or threshold choice
TECH_HOURS_PER_DAY = 8.0         # inspection budget
HOURS_PER_INSPECTION = 2.0
COST_INSPECTION = 40.0           # cost units, edit to match your workshop
COST_FAILURE = 600.0
INSPECTION_CATCH_RATE = 0.85     # assumed chance an inspection finds a developing fault
COOLDOWN_HOURS = 16              # operating hours before the same machine can alert again

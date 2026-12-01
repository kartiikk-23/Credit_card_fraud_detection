"""Global configuration. Change REVIEW_COST here (or via env var) to rerun with another assumption."""
import os
from pathlib import Path

SEED = 42
REVIEW_COST = float(os.environ.get("REVIEW_COST", 10.0))   # currency units per alert (analyst time)
REVIEW_COST_GRID = [1, 5, 10, 25, 50]                      # sensitivity analysis
N_BOOT = int(os.environ.get("N_BOOT", 2000))               # bootstrap resamples
CV_FOLDS = 5
TUNE_N_ITER = int(os.environ.get("TUNE_N_ITER", 6))        # random-search candidates per model
TUNE_NEG_FRAC = 0.25                                       # fraction of non-fraud kept ONLY while tuning (speed)
PRECISION_TARGET = 0.90

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("CC_CSV", ROOT / "data" / "creditcard.csv"))
OUT = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models"))
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["log1p_Amount", "hour_sin", "hour_cos"]

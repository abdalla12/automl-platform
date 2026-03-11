import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:///./mlruns")
MAX_UPLOAD_SIZE_MB = 500
OPTUNA_N_TRIALS = 5
CV_FOLDS = 3
QUICK_CV_FOLDS = 2
TOP_K_MODELS = 2
MISSING_THRESHOLD = 0.50
HIGH_CARDINALITY_THRESHOLD = 50
RANDOM_STATE = 42

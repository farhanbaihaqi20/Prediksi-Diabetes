"""Repository paths. Every module resolves files through here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "diabetes.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "diabetes_models.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
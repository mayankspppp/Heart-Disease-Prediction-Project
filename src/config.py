"""Central application configuration."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'heartcare.db'}")
DATA_RETENTION_DAYS = int(os.getenv("DATA_RETENTION_DAYS", "0"))
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
DISCLAIMER = (
    "This educational prototype does not diagnose heart disease or replace "
    "a qualified healthcare professional. Results are uncertain and require "
    "professional medical assessment."
)

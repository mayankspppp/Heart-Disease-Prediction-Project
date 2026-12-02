"""Safe model loading and prediction."""

import json
import joblib
import pandas as pd

from .config import METADATA_PATH, MODEL_PATH
from .validation import validate_patient_input


class ModelNotReadyError(RuntimeError):
    pass


def load_model_and_metadata():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise ModelNotReadyError("Run 'python -m src.train' to train the model.")
    return joblib.load(MODEL_PATH), json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def predict_patient(values: dict) -> dict:
    clean = validate_patient_input(values)
    model, metadata = load_model_and_metadata()
    frame = pd.DataFrame([clean])
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = int(model.predict(frame)[0])
    return {
        "prediction": prediction,
        "probability": probability,
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "explanation_summary": "The estimate reflects associations learned from the training dataset, not individual medical causation.",
    }

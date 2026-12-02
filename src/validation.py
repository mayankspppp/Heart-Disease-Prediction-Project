"""Input and dataset validation."""

import numpy as np

REQUIRED_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

LIMITS = {
    "age": (18, 120), "sex": (0, 1), "cp": (0, 3),
    "trestbps": (50, 300), "chol": (50, 700), "fbs": (0, 1),
    "restecg": (0, 2), "thalach": (50, 250), "exang": (0, 1),
    "oldpeak": (0.0, 10.0), "slope": (0, 2), "ca": (0, 4), "thal": (0, 3),
}


class ValidationError(ValueError):
    """Raised when application or dataset input is invalid."""


def validate_dataset(frame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValidationError(f"Missing required columns: {missing}")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValidationError("Dataset contains missing values")
    if not set(frame["target"].dropna().unique()).issubset({0, 1}):
        raise ValidationError("Target must contain only 0 and 1")


def validate_patient_input(values: dict) -> dict:
    """Validate and normalize a single patient record."""
    result = {}
    for field, (minimum, maximum) in LIMITS.items():
        if field not in values:
            raise ValidationError(f"Missing patient field: {field}")
        try:
            value = float(values[field])
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{field} must be numeric") from exc
        if not np.isfinite(value):
            raise ValidationError(f"{field} must be finite")
        if value < minimum or value > maximum:
            raise ValidationError(f"{field} must be between {minimum} and {maximum}")
        if (field == "ca" and value == 4) or (field == "thal" and value == 0):
            result[field] = np.nan
        else:
            result[field] = (
                int(value)
                if field in CATEGORICAL_FEATURES or field in ("age", "trestbps", "chol", "thalach")
                else value
            )
    return result

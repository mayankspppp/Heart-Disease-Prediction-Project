"""Dataset loading and basic profiling utilities."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from .validation import validate_dataset


@dataclass
class DatasetProfile:
    records: int
    features: int
    target_distribution: dict
    missing_values: dict
    duplicate_rows: int
    dtypes: dict


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, DatasetProfile]:
    """Load, validate, and profile the heart dataset without modifying the source."""
    raw_frame = pd.read_csv(path)
    validate_dataset(raw_frame)
    duplicate_rows = int(raw_frame.duplicated().sum())
    from .data_harmonization import harmonize_dataset
    frame, _ = harmonize_dataset(
        raw_frame, "existing_cleveland", "Cleveland (project-provided CSV)"
    )
    frame = frame[
        ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
         "exang", "oldpeak", "slope", "ca", "thal", "target"]
    ].copy()
    profile = DatasetProfile(
        records=len(frame),
        features=len(frame.columns) - 1,
        target_distribution=frame["target"].value_counts().sort_index().to_dict(),
        missing_values=frame.isna().sum().to_dict(),
        duplicate_rows=duplicate_rows,
        dtypes={name: str(dtype) for name, dtype in frame.dtypes.items()},
    )
    return frame, profile

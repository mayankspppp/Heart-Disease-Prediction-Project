"""Feature, missing-value, and target harmonization for source datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .validation import CATEGORICAL_FEATURES, LIMITS, NUMERIC_FEATURES

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CANONICAL_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal",
]
SOURCE_RANGE_LIMITS = {
    "age": (18, 120), "sex": (0, 1), "cp": (1, 4),
    "trestbps": (50, 300), "chol": (1, 700), "fbs": (0, 1),
    "restecg": (0, 2), "thalach": (50, 250), "exang": (0, 1),
    "oldpeak": (0, 10), "slope": (1, 3), "ca": (0, 3),
}
THAL_UCI_TO_CANONICAL = {3: 1, 6: 2, 7: 3}


def harmonize_dataset(frame: pd.DataFrame, source: str, site: str) -> tuple[pd.DataFrame, dict]:
    """Normalize source column names/codes; invalid feature values become missing, not invented."""
    missing_columns = [column for column in CANONICAL_COLUMNS + ["target"] if column not in frame]
    if missing_columns:
        raise ValueError(f"{site}: missing columns {missing_columns}")

    data = frame[CANONICAL_COLUMNS + ["target"]].copy()
    for column in CANONICAL_COLUMNS + ["target"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    raw_missing = data.isna().sum().to_dict()
    invalid_counts = {}
    sentinel_counts = {}
    is_uci_original = source in {"uci_heart_disease", "uci_statlog_heart"}
    if is_uci_original:
        for column, (minimum, maximum) in SOURCE_RANGE_LIMITS.items():
            invalid = data[column].notna() & ~data[column].between(minimum, maximum)
            invalid_counts[column] = int(invalid.sum())
            data.loc[invalid, column] = np.nan
        if source == "uci_heart_disease":
            invalid_thal = data["thal"].notna() & ~data["thal"].isin(THAL_UCI_TO_CANONICAL)
            invalid_counts["thal"] = int(invalid_thal.sum())
            data["thal"] = data["thal"].map(THAL_UCI_TO_CANONICAL)
            data["cp"] = data["cp"] - 1
            data["slope"] = data["slope"] - 1
            data["target"] = data["target"].map(lambda value: 0 if value == 0 else 1 if value in {1, 2, 3, 4} else np.nan)
        else:
            invalid_thal = data["thal"].notna() & ~data["thal"].isin(THAL_UCI_TO_CANONICAL)
            invalid_counts["thal"] = int(invalid_thal.sum())
            data["thal"] = data["thal"].map(THAL_UCI_TO_CANONICAL)
            data["cp"] = data["cp"] - 1
            data["slope"] = data["slope"] - 1
            data["target"] = data["target"].map({1: 0, 2: 1})
    else:
        for column, (minimum, maximum) in LIMITS.items():
            if column == "target":
                continue
            invalid = data[column].notna() & ~data[column].between(minimum, maximum)
            invalid_counts[column] = int(invalid.sum())
            data.loc[invalid, column] = np.nan
        if source == "existing_cleveland":
            sentinel_counts = {
                "ca=4": int(data["ca"].eq(4).sum()),
                "thal=0": int(data["thal"].eq(0).sum()),
            }
            data["cp"] = 3 - data["cp"]
            data["restecg"] = data["restecg"].map({0: 2, 1: 0, 2: 1})
            data["slope"] = 2 - data["slope"]
            data["ca"] = data["ca"].replace(4, np.nan)
            data["thal"] = data["thal"].map({0: np.nan, 1: 2, 2: 1, 3: 3})
            data["target"] = data["target"].map({0: 1, 1: 0})
        else:
            sentinel_counts = {}
            data["target"] = data["target"].map({0: 0, 1: 1})

    target_invalid = data["target"].notna() & ~data["target"].isin([0, 1])
    invalid_counts["target"] = int(target_invalid.sum())
    data.loc[target_invalid, "target"] = np.nan
    no_target = int(data["target"].isna().sum())
    data = data.dropna(subset=["target"]).copy()
    data["target"] = data["target"].astype(int)

    duplicate_rows = int(data.duplicated(subset=CANONICAL_COLUMNS + ["target"]).sum())
    data = data.drop_duplicates(subset=CANONICAL_COLUMNS + ["target"]).copy()
    feature_groups = data.groupby(CANONICAL_COLUMNS, dropna=False).ngroup()
    group_labels = data.assign(_feature_group=feature_groups).groupby(
        "_feature_group"
    )["target"].nunique()
    conflicting_groups = set(group_labels[group_labels > 1].index)
    conflicting_mask = feature_groups.isin(conflicting_groups)
    conflicting_rows_removed = int(conflicting_mask.sum())
    data = data.loc[~conflicting_mask].copy()
    metadata = {
        "source": source,
        "site": site,
        "records_received": len(frame),
        "records_with_missing_target_excluded": no_target,
        "records_after_duplicate_removal": len(data),
        "duplicate_rows_removed": duplicate_rows,
        "conflicting_feature_rows_removed": conflicting_rows_removed,
        "missing_values_before_cleaning": {key: int(value) for key, value in raw_missing.items()},
        "missing_values_after_range_validation": {
            key: int(value) for key, value in data[CANONICAL_COLUMNS].isna().sum().items()
        },
        "invalid_values_set_missing": invalid_counts,
        "known_source_sentinels_set_missing": sentinel_counts,
        "target_distribution": {
            str(key): int(value) for key, value in data["target"].value_counts().sort_index().items()
        },
        "target_encoding_after_harmonization": "0=no detected disease; 1=source label indicates disease present",
    }
    data["source"] = source
    data["site"] = site
    return data[CANONICAL_COLUMNS + ["target", "source", "site"]], metadata


def harmonize_all(raw_datasets: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    harmonized, reports = {}, {}
    for name, frame in raw_datasets.items():
        source = str(frame["source"].iloc[0])
        site = str(frame["site"].iloc[0])
        harmonized[name], reports[name] = harmonize_dataset(frame, source, site)
    return harmonized, reports

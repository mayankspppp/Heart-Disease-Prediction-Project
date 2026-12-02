"""Dataset registry, harmonization, quality summaries, and overlap checks."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT
from .data_harmonization import CANONICAL_COLUMNS, harmonize_all
from .data_ingestion import SOURCE_METADATA_PATH, ingest_all

DATASET_PROFILE_PATH = PROJECT_ROOT / "data" / "dataset_profiles.json"


def _record_key(row: pd.Series) -> tuple | None:
    values = tuple(row[column] for column in CANONICAL_COLUMNS)
    if any(pd.isna(value) for value in values):
        return None
    return values


def find_cross_dataset_overlaps(datasets: dict[str, pd.DataFrame]) -> dict:
    """Report exact complete-feature overlap, independent of target labels."""
    records = {}
    targets = {}
    for name, frame in datasets.items():
        records[name] = set()
        targets[name] = {}
        for _, row in frame.iterrows():
            key = _record_key(row)
            if key is not None:
                records[name].add(key)
                targets[name].setdefault(key, set()).add(int(row["target"]))
    overlaps = {}
    for left, right in combinations(records, 2):
        shared = records[left] & records[right]
        if shared:
            overlaps[f"{left}::{right}"] = {
                "exact_complete_feature_records": len(shared),
                "matching_target_records": sum(
                    1 for key in shared if targets[left][key] & targets[right][key]
                ),
            }
    return overlaps


def load_datasets(persist_profiles: bool = True) -> tuple[dict[str, pd.DataFrame], dict]:
    """Ingest, standardize, validate, and summarize all configured public datasets."""
    raw = ingest_all()
    datasets, reports = harmonize_all(raw)
    overlap_report = find_cross_dataset_overlaps(datasets)
    source_metadata = (
        json.loads(SOURCE_METADATA_PATH.read_text(encoding="utf-8"))
        if SOURCE_METADATA_PATH.exists() else {}
    )
    source_metadata["existing_cleveland"] = {
        "repository_url": None,
        "data_path": "heart.csv",
        "provenance": "Project-provided Cleveland-derived CSV; source file preserved unchanged.",
        "license": "Not specified in project materials.",
    }
    summary = {
        "datasets": reports,
        "source_metadata": source_metadata,
        "cross_dataset_overlaps": overlap_report,
        "feature_columns": CANONICAL_COLUMNS,
        "note": (
            "Exact overlap checks use complete, harmonized feature rows and do not "
            "establish patient identity or dataset independence."
        ),
    }
    if persist_profiles:
        DATASET_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATASET_PROFILE_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return datasets, summary


def load_saved_profiles(path: str | Path = DATASET_PROFILE_PATH) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

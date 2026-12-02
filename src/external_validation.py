"""Pre-registered multi-dataset evaluations with external data held out from fitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline

from .config import PROJECT_ROOT, RANDOM_STATE
from .data_harmonization import CANONICAL_COLUMNS
from .dataset_manager import find_cross_dataset_overlaps, load_datasets
from .preprocessing import build_preprocessor

RESULTS_PATH = PROJECT_ROOT / "reports" / "multi_dataset_results.json"
MODEL_NAME = "Logistic Regression"
TEST_SIZE = 0.25
THRESHOLD = 0.5


def _new_pipeline(feature_columns: list[str] | None = None) -> Pipeline:
    feature_columns = CANONICAL_COLUMNS if feature_columns is None else feature_columns
    numeric_features = [name for name in feature_columns if name in {
        "age", "trestbps", "chol", "thalach", "oldpeak"
    }]
    categorical_features = [name for name in feature_columns if name in {
        "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
    }]
    return Pipeline([
        ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
        ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)),
    ])


def _expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (probability >= lower) & (
            probability < upper if upper < 1 else probability <= upper
        )
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(probability[mask].mean()))
    return ece


def probability_metrics(y_true, probability, threshold: float = THRESHOLD) -> dict:
    """Evaluate thresholded performance and probability calibration."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-8, 1 - 1e-8)
    predicted = (p >= threshold).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    two_classes = len(np.unique(y)) == 2
    return {
        "records": int(len(y)),
        "target_distribution": {str(int(label)): int(count) for label, count in zip(*np.unique(y, return_counts=True))},
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "sensitivity": float(recall_score(y, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "pr_auc": float(average_precision_score(y, p)) if two_classes else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "calibration": {
            "brier_score": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "expected_calibration_error_10_bins": _expected_calibration_error(y, p),
            "note": "Calibration metrics are dataset-dependent estimates, not evidence of clinical calibration.",
        },
    }


def _holdout_evaluation(frame: pd.DataFrame) -> dict:
    X = frame[CANONICAL_COLUMNS]
    y = frame["target"]
    train_x, test_x, train_y, test_y = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = CalibratedClassifierCV(
        _new_pipeline(), method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    model.fit(train_x, train_y)
    return probability_metrics(test_y, model.predict_proba(test_x)[:, 1])


def _cv_evaluation(frame: pd.DataFrame) -> dict:
    feature_columns = [
        column for column in CANONICAL_COLUMNS if frame[column].notna().any()
    ]
    X = frame[feature_columns]
    y = frame["target"]
    minimum_class_count = int(y.value_counts().min())
    if minimum_class_count < 2:
        return {
            "status": "not_evaluable",
            "reason": "At least two examples per target class are required for stratified cross-validation.",
            "records": int(len(frame)),
        }
    folds = min(5, minimum_class_count)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    probability = cross_val_predict(
        _new_pipeline(feature_columns), X, y, cv=cv, method="predict_proba", n_jobs=1,
    )[:, 1]
    metrics = probability_metrics(y, probability)
    metrics["cross_validation_folds"] = folds
    metrics["evaluation_type"] = "out-of-fold predictions; no external dataset used for fitting"
    return metrics


def _remove_training_overlap(training: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    def keys(frame):
        complete = frame[CANONICAL_COLUMNS].notna().all(axis=1)
        return {
            tuple(row)
            for row in frame.loc[complete, CANONICAL_COLUMNS].itertuples(index=False, name=None)
        }

    training_keys = keys(training)
    evaluation_keys = evaluation[CANONICAL_COLUMNS].apply(
        lambda row: tuple(row) if row.notna().all() else None, axis=1
    )
    overlap = evaluation_keys.isin(training_keys)
    return evaluation.loc[~overlap].copy(), int(overlap.sum())


def _deduplicate_training_sources(training: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    feature_target_keys = CANONICAL_COLUMNS + ["target"]
    duplicate_input_mask = training.duplicated(subset=CANONICAL_COLUMNS, keep=False)
    duplicated_inputs = training.loc[duplicate_input_mask]
    conflicting_keys = set()
    if not duplicated_inputs.empty:
        labels_per_input = duplicated_inputs.groupby(CANONICAL_COLUMNS, dropna=False)["target"].nunique()
        conflicting_keys = set(labels_per_input[labels_per_input > 1].index.tolist())
    if conflicting_keys:
        conflict_mask = training.set_index(CANONICAL_COLUMNS).index.isin(conflicting_keys)
        conflicting_count = int(conflict_mask.sum())
        training = training.loc[~conflict_mask].copy()
    else:
        conflicting_count = 0
    before = len(training)
    training = training.drop_duplicates(subset=feature_target_keys).copy()
    return training, {
        "conflicting_feature_rows_removed": conflicting_count,
        "duplicate_feature_target_rows_removed": before - len(training),
    }


def run_multi_dataset_experiments(
    datasets: dict[str, pd.DataFrame] | None = None,
    summary: dict | None = None,
    results_path: str | Path = RESULTS_PATH,
) -> dict:
    """Run A-D with fixed algorithms and no tuning on external validation sites."""
    if datasets is None or summary is None:
        datasets, summary = load_datasets()

    overlaps = summary.get("cross_dataset_overlaps") or find_cross_dataset_overlaps(datasets)
    required = {"existing_cleveland", "cleveland", "hungarian", "switzerland", "long_beach_va", "statlog"}
    absent = required - set(datasets)
    if absent:
        raise ValueError(f"Missing datasets required for experiments: {sorted(absent)}")

    experiment_a = _holdout_evaluation(datasets["existing_cleveland"])

    training = pd.concat(
        [datasets["cleveland"], datasets["hungarian"]], ignore_index=True
    )
    training, training_deduplication = _deduplicate_training_sources(training)
    if training["target"].nunique() != 2 or training["target"].value_counts().min() < 5:
        raise ValueError("Experiment B requires at least five training examples in each target class.")

    model_b = CalibratedClassifierCV(
        _new_pipeline(), method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    model_b.fit(training[CANONICAL_COLUMNS], training["target"])
    external_results = {}
    for site in ("switzerland", "long_beach_va"):
        external, overlap_count = _remove_training_overlap(training, datasets[site])
        if external.empty or external["target"].nunique() != 2:
            external_results[site] = {
                "status": "not_evaluable",
                "records_after_overlap_exclusion": int(len(external)),
                "training_overlap_records_excluded": overlap_count,
                "reason": "No independent rows with both target classes remain after exact overlap exclusion.",
            }
            continue
        external_results[site] = probability_metrics(
            external["target"],
            model_b.predict_proba(external[CANONICAL_COLUMNS])[:, 1],
        )
        external_results[site]["training_overlap_records_excluded"] = overlap_count
        external_results[site]["evaluation_type"] = "external validation; no tuning on this site"

    experiment_c = {
        name: _cv_evaluation(frame)
        for name, frame in datasets.items()
    }
    statlog_matches = {
        key: value for key, value in overlaps.items()
        if "statlog" in key.lower()
    }
    experiment_d = {
        "evaluation": _holdout_evaluation(datasets["statlog"]),
        "cross_dataset_exact_overlap": statlog_matches,
        "note": (
            "Statlog is reported as a within-dataset holdout. Exact overlap checks "
            "are informative only; the source documentation describes it as similar "
            "to the UCI Heart Disease data, so it is not claimed to be independent."
        ),
    }

    result = {
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "model": MODEL_NAME,
        "configuration": {
            "random_state": RANDOM_STATE,
            "threshold": THRESHOLD,
            "holdout_fraction": TEST_SIZE,
            "preprocessing": "median/mode imputation, standard scaling for numeric, one-hot categorical",
            "external_validation_tuning": "none",
        },
        "provenance": summary.get("source_metadata", {}),
        "dataset_profiles": summary["datasets"],
        "cross_dataset_overlaps": overlaps,
        "experiments": {
            "A_existing_cleveland_holdout": experiment_a,
            "B_cleveland_hungarian_external_validation": {
                "training_records_after_deduplication": int(len(training)),
                "training_target_distribution": {
                    str(int(key)): int(value) for key, value in training["target"].value_counts().sort_index().items()
                },
                "training_deduplication": training_deduplication,
                "external_sites": external_results,
            },
            "C_individual_dataset_out_of_fold_comparison": experiment_c,
            "D_statlog_separate_holdout": experiment_d,
        },
        "limitations": [
            "Datasets are small and historically collected; no contemporary clinical validation.",
            "Site populations and measurement practices differ; metrics are not directly interchangeable.",
            "Exact feature overlap does not establish patient identity or independence.",
            "The local heart.csv is Cleveland-derived; it is not independent from UCI Cleveland.",
            "Probability calibration metrics on small datasets are imprecise and not clinical calibration evidence.",
        ],
    }
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result

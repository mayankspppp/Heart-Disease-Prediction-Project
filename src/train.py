"""Training, tuning, and model comparison."""

import json
import joblib
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold, train_test_split, cross_validate, RandomizedSearchCV,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from .config import DATA_PATH, METADATA_PATH, MODEL_PATH, RANDOM_STATE
from .data_loader import load_dataset
from .preprocessing import build_preprocessor
from .evaluate import evaluate_model


MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
    "Support Vector Machine": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}
if XGBClassifier is not None:
    MODELS["XGBoost"] = XGBClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=3,
        random_state=RANDOM_STATE, eval_metric="logloss",
    )


def train_and_save(data_path: str | Path = DATA_PATH) -> dict:
    frame, profile = load_dataset(data_path)
    X = frame.drop(columns=["target"])
    y = frame["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    trained = {}

    for name, estimator in MODELS.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        if name == "Random Forest":
            candidate = RandomizedSearchCV(
                pipeline,
                {"model__n_estimators": [100, 200, 300],
                 "model__max_depth": [None, 5, 10],
                 "model__min_samples_leaf": [1, 2, 4]},
                n_iter=8,
                cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE + 1),
                scoring="recall", random_state=RANDOM_STATE, n_jobs=1,
            )
            scores = cross_validate(
                candidate, X_train, y_train, cv=cv,
                scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
            )
            candidate.fit(X_train, y_train)
            pipeline = candidate.best_estimator_
        else:
            scores = cross_validate(
                pipeline, X_train, y_train, cv=cv,
                scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
            )
            pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        metrics["cv"] = {
            metric: {"mean": float(scores[f"test_{metric}"].mean()), "std": float(scores[f"test_{metric}"].std())}
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
        }
        results[name] = metrics
        trained[name] = pipeline

    best_name = select_best_model(results)
    best = trained[best_name]
    calibrated = CalibratedClassifierCV(best, method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    calibrated_metrics = evaluate_model(calibrated, X_test, y_test)
    permutation = permutation_importance(
        calibrated, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE,
        scoring="recall", n_jobs=1,
    )
    feature_importance = [
        {
            "feature": feature,
            "importance": float(importance),
            "std": float(std),
        }
        for feature, importance, std in zip(
            X.columns, permutation.importances_mean, permutation.importances_std
        )
    ]
    feature_importance.sort(key=lambda row: row["importance"], reverse=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated, MODEL_PATH)
    metadata = {
        "model_name": best_name,
        "model_version": "1.0.0",
        "selection_basis": (
            "Training-fold cross-validation sensitivity (recall), then F1 and ROC-AUC; "
            "the held-out test set was not used for model selection."
        ),
        "target": "target (1 = dataset label indicating heart-disease presence)",
        "feature_names": list(X.columns),
        "test_metrics": calibrated_metrics,
        "test_permutation_importance": feature_importance,
        "model_comparison": results,
        "dataset_profile": {
            "records": profile.records,
            "features": profile.features,
            "target_distribution": profile.target_distribution,
            "missing_values": profile.missing_values,
            "duplicate_rows": profile.duplicate_rows,
        },
        "limitations": [
            "Small, retrospective dataset",
            "No external clinical validation",
            "Not a diagnostic device",
            "Probability does not establish a clinically validated risk category",
        ],
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def select_best_model(results: dict) -> str:
    """Select by training-fold CV results, never by held-out test metrics."""
    return max(
        results,
        key=lambda name: (
            results[name]["cv"]["recall"]["mean"],
            results[name]["cv"]["f1"]["mean"],
            results[name]["cv"]["roc_auc"]["mean"],
        ),
    )


if __name__ == "__main__":
    print(json.dumps(train_and_save(), indent=2))

from src.predict import load_model_and_metadata
from src.train import select_best_model


def test_model_artifacts_exist():
    model, metadata = load_model_and_metadata()
    assert model is not None
    assert metadata["model_version"] == "1.0.0"


def test_model_selection_uses_cross_validation_not_test_metrics():
    results = {
        "A": {
            "recall": 0.1, "f1": 0.1, "roc_auc": 0.1,
            "cv": {
                "recall": {"mean": 0.8}, "f1": {"mean": 0.7},
                "roc_auc": {"mean": 0.75},
            },
        },
        "B": {
            "recall": 1.0, "f1": 1.0, "roc_auc": 1.0,
            "cv": {
                "recall": {"mean": 0.7}, "f1": {"mean": 0.9},
                "roc_auc": {"mean": 0.95},
            },
        },
    }
    assert select_best_model(results) == "A"

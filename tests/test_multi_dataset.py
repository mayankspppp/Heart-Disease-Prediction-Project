import numpy as np
import pandas as pd

from src.data_harmonization import harmonize_dataset
from src.dataset_manager import find_cross_dataset_overlaps
from src.external_validation import probability_metrics
from src.validation import validate_patient_input


def test_uci_target_and_category_codes_are_normalized():
    source = pd.DataFrame([{
        "age": 60, "sex": 1, "cp": 1, "trestbps": 120, "chol": 210,
        "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 3, "target": 0,
    }, {
        "age": 61, "sex": 0, "cp": 4, "trestbps": 130, "chol": 220,
        "fbs": 1, "restecg": 2, "thalach": 140, "exang": 1,
        "oldpeak": 2.0, "slope": 3, "ca": 1, "thal": 7, "target": 4,
    }])
    standardized, report = harmonize_dataset(source, "uci_heart_disease", "cleveland")
    assert standardized["target"].tolist() == [0, 1]
    assert standardized["cp"].tolist() == [0, 3]
    assert standardized["slope"].tolist() == [0, 2]
    assert standardized["thal"].tolist() == [1, 3]
    assert report["target_distribution"] == {"0": 1, "1": 1}


def test_project_csv_inverted_labels_and_categories_are_normalized():
    source = pd.DataFrame([{
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1, "target": 1,
    }])
    standardized, _ = harmonize_dataset(source, "existing_cleveland", "project CSV")
    row = standardized.iloc[0]
    assert row["target"] == 0
    assert row["cp"] == 0
    assert row["restecg"] == 2
    assert row["slope"] == 2
    assert row["thal"] == 2


def test_statlog_target_conversion_and_missing_values():
    source = pd.DataFrame([{
        "age": 70, "sex": 1, "cp": 4, "trestbps": 130, "chol": 322,
        "fbs": 0, "restecg": 2, "thalach": 109, "exang": 0,
        "oldpeak": 2.4, "slope": 2, "ca": 3, "thal": 3, "target": 1,
    }, {
        "age": 67, "sex": 0, "cp": 3, "trestbps": 115, "chol": np.nan,
        "fbs": 0, "restecg": 2, "thalach": 160, "exang": 0,
        "oldpeak": 1.6, "slope": 2, "ca": 0, "thal": 7, "target": 2,
    }])
    standardized, report = harmonize_dataset(source, "uci_statlog_heart", "statlog")
    assert standardized["target"].tolist() == [0, 1]
    assert standardized.iloc[0]["cp"] == 3
    assert standardized.iloc[0]["slope"] == 1
    assert pd.isna(standardized.iloc[1]["chol"])
    assert report["missing_values_after_range_validation"]["chol"] == 1


def test_overlap_uses_features_even_when_targets_disagree():
    record = {
        "age": 60, "sex": 1, "cp": 0, "trestbps": 120, "chol": 210,
        "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 0, "ca": 0, "thal": 1,
    }
    left = pd.DataFrame([{**record, "target": 0}])
    right = pd.DataFrame([{**record, "target": 1}])
    result = find_cross_dataset_overlaps({"cleveland": left, "statlog": right})
    assert result["cleveland::statlog"] == {
        "exact_complete_feature_records": 1,
        "matching_target_records": 0,
    }


def test_external_metrics_include_confusion_and_calibration():
    result = probability_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["specificity"] == 0.5
    assert set(result["calibration"]) >= {
        "brier_score", "log_loss", "expected_calibration_error_10_bins"
    }


def test_patient_sentinel_codes_become_missing_not_categories():
    patient = {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 130, "chol": 240,
        "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 1, "ca": 4, "thal": 0,
    }
    normalized = validate_patient_input(patient)
    assert np.isnan(normalized["ca"])
    assert np.isnan(normalized["thal"])

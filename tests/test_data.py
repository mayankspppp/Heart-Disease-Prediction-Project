from src.config import DATA_PATH
from src.data_loader import load_dataset
from src.validation import validate_patient_input


def test_dataset_loads():
    frame, profile = load_dataset(DATA_PATH)
    assert profile.records == 302
    assert profile.features == 13
    assert profile.target_distribution == {0: 164, 1: 138}
    assert profile.missing_values["age"] == 0


def test_patient_validation():
    values = {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 130, "chol": 240,
        "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2,
    }
    assert validate_patient_input(values)["age"] == 55

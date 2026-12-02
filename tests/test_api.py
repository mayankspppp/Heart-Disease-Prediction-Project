from fastapi.testclient import TestClient
from api.main import app


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_validates_and_returns_probability():
    client = TestClient(app)
    patient = {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 130, "chol": 240,
        "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2,
    }
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1
    assert response.json()["model_version"] == "1.0.0"

    patient["cp"] = 4
    assert client.post("/predict", json=patient).status_code == 422

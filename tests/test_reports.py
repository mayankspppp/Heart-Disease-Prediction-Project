from src.report_generator import generate_report


def test_pdf_generation(tmp_path):
    values = {"age": 55, "chol": 240}
    prediction = {
        "model_name": "Test", "model_version": "1.0",
        "probability": 0.42, "prediction": 1,
        "explanation_summary": "Test explanation",
    }
    path = generate_report(values, prediction, "TEST", tmp_path / "report.pdf")
    assert path.exists()
    assert path.stat().st_size > 100

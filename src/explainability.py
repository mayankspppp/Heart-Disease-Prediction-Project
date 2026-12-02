"""Permutation and model-coefficient explanations."""

import pandas as pd
from sklearn.inspection import permutation_importance


def _probability_predictor(model, feature_names):
    def predict(values):
        frame = pd.DataFrame(values, columns=feature_names)
        return model.predict_proba(frame)[:, 1]

    return predict


def local_shap_explanation(model, background, values: dict) -> dict:
    """Explain one estimate with SHAP, with a transparent perturbation fallback."""
    feature_names = list(background.columns)
    patient = pd.DataFrame([values], columns=feature_names)
    predictor = _probability_predictor(model, feature_names)
    background_sample = background.sample(
        n=min(30, len(background)), random_state=42
    )
    try:
        import shap
        explainer = shap.Explainer(
            predictor, background_sample, algorithm="permutation"
        )
        explanation = explainer(
            patient, max_evals=2 * len(feature_names) + 1
        )
        contributions = explanation.values[0]
        base_value = float(explanation.base_values[0])
        return {
            "source": "SHAP permutation",
            "base_value": base_value,
            "prediction": float(predictor(patient.to_numpy())[0]),
            "features": [
                {
                    "feature": feature,
                    "value": values.get(feature),
                    "contribution": float(contribution),
                }
                for feature, contribution in zip(feature_names, contributions)
            ],
        }
    except (ImportError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        original_probability = float(predictor(patient.to_numpy())[0])
        reference = {}
        for feature in feature_names:
            column = background[feature].dropna()
            if column.empty:
                continue
            if feature in {"age", "trestbps", "chol", "thalach", "oldpeak"}:
                reference[feature] = float(column.median())
            else:
                reference[feature] = column.mode().iloc[0]
        contributions = []
        for feature in feature_names:
            value = values.get(feature)
            if pd.isna(value) or feature not in reference:
                change = 0.0
            else:
                perturbed = patient.copy()
                perturbed.loc[0, feature] = reference[feature]
                changed_probability = float(predictor(perturbed.to_numpy())[0])
                change = original_probability - changed_probability
            contributions.append({
                "feature": feature,
                "value": value,
                "contribution": change,
            })
        return {
            "source": "One-feature-at-a-time sensitivity",
            "prediction": original_probability,
            "features": contributions,
            "fallback_reason": f"{type(exc).__name__}: {exc}",
        }


def global_shap_importance(model, background, sample_size: int = 30) -> dict:
    """Return mean absolute SHAP values for a reproducible sample."""
    feature_names = list(background.columns)
    predictor = _probability_predictor(model, feature_names)
    background_sample = background.sample(
        n=min(sample_size, len(background)), random_state=42
    )
    explained_sample = background_sample
    try:
        import shap
        explainer = shap.Explainer(
            predictor, background_sample, algorithm="permutation"
        )
        explanation = explainer(
            explained_sample, max_evals=2 * len(feature_names) + 1
        )
        values = explanation.values
        importance = abs(values).mean(axis=0)
        return {
            "source": "SHAP permutation",
            "sample_size": len(explained_sample),
            "importance": [
                {"feature": feature, "importance": float(value)}
                for feature, value in zip(feature_names, importance)
            ],
        }
    except (ImportError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        return {
            "source": "SHAP unavailable",
            "sample_size": len(explained_sample),
            "importance": [],
            "fallback_reason": f"{type(exc).__name__}: {exc}",
        }


def permutation_feature_importance(model, X, y) -> pd.DataFrame:
    result = permutation_importance(model, X, y, n_repeats=20, random_state=42, scoring="recall")
    return pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False)


def local_feature_summary(values: dict) -> pd.DataFrame:
    """Provide transparent, non-causal dataset-range context for a patient record."""
    reference = {
        "age": "age in years",
        "sex": "sex: 0 = female, 1 = male in the dataset",
        "cp": "chest pain category",
        "trestbps": "resting blood pressure",
        "chol": "serum cholesterol",
        "fbs": "fasting blood sugar > 120 mg/dl",
        "restecg": "resting ECG category",
        "thalach": "maximum heart rate",
        "exang": "exercise-induced angina",
        "oldpeak": "ST depression induced by exercise",
        "slope": "ST segment slope",
        "ca": "major vessels count",
        "thal": "thalassemia category",
    }
    return pd.DataFrame([
        {"feature": key, "value": value, "description": reference[key]}
        for key, value in values.items()
    ])

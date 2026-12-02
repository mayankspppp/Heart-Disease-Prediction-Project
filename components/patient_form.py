"""Grouped patient assessment form."""

import streamlit as st


def render_patient_form() -> tuple[dict, bool, bool]:
    st.caption(
        "Enter the measurements available to you. Values use the historical dataset's "
        "coding and are not a substitute for clinical interpretation."
    )
    with st.form("patient_assessment"):
        st.subheader("Basic Information")
        age_col, sex_col = st.columns(2)
        age = age_col.number_input("Age (years)", 18, 120, 55, help="Age range accepted by this prototype.")
        sex = sex_col.selectbox(
            "Sex · dataset encoding", [0, 1],
            format_func=lambda value: "Female (0)" if value == 0 else "Male (1)",
            help="The values reflect the dataset encoding, not gender identity.",
        )

        st.subheader("Vital Signs")
        pressure_col, heart_rate_col = st.columns(2)
        trestbps = pressure_col.number_input(
            "Resting blood pressure (mm Hg)", 50, 300, 130,
            help="Resting blood pressure measurement in mm Hg.",
        )
        thalach = heart_rate_col.number_input(
            "Maximum heart rate (bpm)", 50, 250, 150,
            help="Maximum heart rate recorded during the exercise test.",
        )

        st.subheader("Blood Test Parameters")
        chol_col, fasting_col = st.columns(2)
        chol = chol_col.number_input(
            "Serum cholesterol (mg/dl)", 50, 700, 240,
            help="Serum cholesterol value from the source dataset.",
        )
        fbs = fasting_col.selectbox(
            "Fasting blood sugar > 120 mg/dl", [0, 1],
            format_func=lambda value: "No (0)" if value == 0 else "Yes (1)",
        )

        st.subheader("ECG and Cardiac Parameters")
        cp_col, ecg_col = st.columns(2)
        cp = cp_col.selectbox(
            "Chest pain type", [0, 1, 2, 3],
            format_func=lambda value: {
                0: "0 · Typical angina", 1: "1 · Atypical angina",
                2: "2 · Non-anginal pain", 3: "3 · Asymptomatic",
            }[value],
        )
        restecg = ecg_col.selectbox(
            "Resting ECG", [0, 1, 2],
            format_func=lambda value: {
                0: "0 · Normal", 1: "1 · ST-T abnormality",
                2: "2 · Left ventricular hypertrophy",
            }[value],
        )
        exang_col, oldpeak_col = st.columns(2)
        exang = exang_col.selectbox(
            "Exercise-induced angina", [0, 1],
            format_func=lambda value: "No (0)" if value == 0 else "Yes (1)",
        )
        oldpeak = oldpeak_col.number_input(
            "ST depression (oldpeak)", 0.0, 10.0, 1.0, 0.1,
            help="ST depression induced by exercise relative to rest.",
        )
        slope_col, vessel_col = st.columns(2)
        slope = slope_col.selectbox(
            "ST segment slope", [0, 1, 2],
            format_func=lambda value: {
                0: "0 · Upsloping", 1: "1 · Flat", 2: "2 · Downsloping",
            }[value],
        )
        ca = vessel_col.selectbox(
            "Major vessels (0–3)", [0, 1, 2, 3, 4],
            format_func=lambda value: "Not recorded" if value == 4 else str(value),
            help="Choose Not recorded when no value is available.",
        )
        thal_col, consent_col = st.columns(2)
        thal = thal_col.selectbox(
            "Thalassemia category", [0, 1, 2, 3],
            format_func=lambda value: {
                0: "Not recorded", 1: "Normal",
                2: "Fixed defect", 3: "Reversible defect",
            }[value],
        )
        consent = consent_col.checkbox(
            "Consent to store input locally",
            help="Without consent, only the estimate and model details are stored.",
        )
        submitted = st.form_submit_button("Estimate model output", use_container_width=True)

    return {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }, consent, submitted

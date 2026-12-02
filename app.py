"""HeartCare AI premium Streamlit dashboard."""

import json
from datetime import date

import pandas as pd  # type: ignore[reportMissingModuleSource]
import plotly.graph_objects as go
import streamlit as st

from components.charts import (
    render_assessment_activity,
    render_class_distribution,
    render_confusion_matrix,
    render_importance,
    render_model_comparison,
    render_pr_comparison,
    render_roc_comparison,
    style_figure,
)
from components.metric_cards import render_metric_cards
from components.multi_dataset import render_multi_dataset_page
from components.patient_form import render_patient_form
from components.result_card import render_result_card
from components.sidebar import render_sidebar
from components.theme import apply_theme
from src.config import (
    DATA_PATH,
    DATA_RETENTION_DAYS,
    DISCLAIMER,
    METADATA_PATH,
)
from src.data_loader import load_dataset
from src.database import (
    count_assessments,
    delete_assessment,
    fetch_assessments,
    init_database,
    purge_expired_assessments,
    save_assessment,
)
from src.explainability import global_shap_importance, local_shap_explanation
from src.predict import load_model_and_metadata, predict_patient
from src.report_generator import generate_report
from src.validation import validate_patient_input


st.set_page_config(
    page_title="HeartCare AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_theme()


@st.cache_resource
def initialize_storage() -> int:
    init_database()
    return purge_expired_assessments(DATA_RETENTION_DAYS)


@st.cache_data(show_spinner=False)
def get_dataset(path: str) -> tuple[pd.DataFrame, object]:
    return load_dataset(path)


@st.cache_data(show_spinner=False)
def get_global_explanation(_model_version: str, feature_names: tuple[str, ...]) -> dict:
    model, _ = load_model_and_metadata()
    frame, _ = get_dataset(str(DATA_PATH))
    return global_shap_importance(model, frame[list(feature_names)])


def get_local_explanation(latest: dict, metadata: dict, frame: pd.DataFrame) -> dict:
    feature_names = tuple(metadata.get("feature_names", ()))
    cache_key = (latest["id"], metadata.get("model_version"))
    if st.session_state.get("local_explanation_key") != cache_key:
        model, _ = load_model_and_metadata()
        clean_values = validate_patient_input(latest["values"])
        with st.spinner("Calculating an individual explanation..."):
            explanation = local_shap_explanation(
                model,
                frame[list(feature_names)],
                clean_values,
            )
        st.session_state["local_explanation"] = explanation
        st.session_state["local_explanation_key"] = cache_key
    return st.session_state["local_explanation"]


def read_model_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hc-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="hc-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_overview(profile, metadata: dict) -> None:
    render_page_header(
        "HEARTCARE · OVERVIEW",
        "Welcome to HeartCare AI",
        "Intelligent and explainable heart health risk assessment",
    )
    assessments = count_assessments()
    history = fetch_assessments(limit=100)
    test_metrics = metadata.get("test_metrics", {})
    models = metadata.get("model_comparison", {})
    auc = test_metrics.get("roc_auc")
    render_metric_cards([
        ("Total assessments", f"{assessments:,}", "Stored assessment records"),
        ("Available ML models", str(len(models)), "Compared during training"),
        ("Latest model ROC-AUC", f"{auc:.3f}" if auc is not None else "—",
         "Held-out test set" if auc is not None else "Train a model to populate"),
        ("Dataset records", f"{profile.records:,}", "Validated project dataset"),
    ])

    st.info(DISCLAIMER)
    st.subheader("Performance and activity")
    activity_col, distribution_col = st.columns(2)
    with activity_col:
        render_assessment_activity(history)
    with distribution_col:
        render_class_distribution(profile.target_distribution)
    if models:
        render_model_comparison(models)
        st.caption(
            "The chart reports the saved held-out test results for model comparison. "
            "Model selection uses training-fold cross-validation, not these test metrics."
        )
    st.subheader("Recent assessments")
    if history:
        recent = pd.DataFrame(history[:8])
        recent["created_at"] = pd.to_datetime(recent["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
        recent["output"] = recent["prediction"].map({
            0: "Negative dataset class",
            1: "Positive dataset class",
        })
        recent = recent.rename(columns={
            "id": "ID",
            "created_at": "Date",
            "model_name": "Model",
            "model_version": "Version",
            "probability": "Estimated probability",
            "output": "Model output",
        })
        st.dataframe(
            recent[["ID", "Date", "Model", "Version", "Estimated probability", "Model output"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Recent assessments will appear here when available.")


def render_assessment_page() -> None:
    render_page_header(
        "PATIENT WORKSPACE",
        "Patient Assessment",
        "Enter the available measurements to obtain a model estimate.",
    )
    values, consent, submitted = render_patient_form()
    if submitted:
        try:
            with st.spinner("Running the calibrated model..."):
                result = predict_patient(values)
                assessment_id = save_assessment(
                    values,
                    result["probability"],
                    result["prediction"],
                    result["model_name"],
                    result["model_version"],
                    consent,
                )
            st.session_state["latest_assessment"] = {
                "values": values,
                "result": result,
                "id": assessment_id,
            }
            st.success(f"Assessment #{assessment_id} completed.")
            render_result_card(result)
        except Exception as exc:
            st.error(f"Assessment could not be completed: {exc}")
    elif "latest_assessment" in st.session_state:
        st.divider()
        st.subheader("Latest assessment in this session")
        render_result_card(st.session_state["latest_assessment"]["result"])


def render_risk_page() -> None:
    render_page_header(
        "ASSESSMENT RESULT",
        "Risk Analysis",
        "A model estimate for the dataset label—not a clinical risk score.",
    )
    latest = st.session_state.get("latest_assessment")
    if latest is None:
        st.info("Complete a patient assessment in this session to view its model estimate.")
        return
    render_result_card(latest["result"])
    st.subheader("Contributing features")
    try:
        explanation = get_local_explanation(latest, read_model_metadata(), get_dataset(str(DATA_PATH))[0])
        rows = sorted(
            explanation["features"],
            key=lambda row: abs(row["contribution"]),
            reverse=True,
        )[:8]
        render_importance(
            [
                {"feature": row["feature"], "importance": row["contribution"]}
                for row in rows
            ],
            f"Individual model contributions · {explanation['source']}",
            value_key="importance",
        )
        st.caption(
            "Contributions describe model behavior for this input and are not causal or clinical explanations."
        )
    except Exception as exc:
        st.error(f"Could not calculate feature contributions: {exc}")
    with st.expander("Model uncertainty and limitations"):
        st.write(
            "This prototype does not calculate an individual confidence interval or a validated "
            "uncertainty estimate. The displayed probability is a model output for the training "
            "dataset label; it may be miscalibrated or fail to generalize to this person or setting."
        )
    st.warning(DISCLAIMER)


def render_cv_chart(comparison: dict) -> None:
    names = [name for name, result in comparison.items() if result.get("cv")]
    if not names:
        st.info("Training-fold cross-validation results are not available.")
        return
    figure = go.Figure()
    for label, key, color in [
        ("ROC-AUC", "roc_auc", "#14B8A6"),
        ("Recall", "recall", "#67E8F9"),
        ("F1", "f1", "#8B9EFF"),
    ]:
        figure.add_bar(
            name=label,
            x=names,
            y=[comparison[name]["cv"][key]["mean"] for name in names],
            error_y={
                "type": "data",
                "array": [comparison[name]["cv"][key]["std"] for name in names],
                "visible": True,
            },
            marker_color=color,
        )
    figure.update_layout(
        title="Cross-validation on training data · mean ± standard deviation",
        barmode="group",
        yaxis_title="Score",
        yaxis_range=[0, 1],
    )
    st.plotly_chart(style_figure(figure, 390), use_container_width=True)


def render_model_analytics(metadata: dict) -> None:
    render_page_header(
        "MODEL PERFORMANCE",
        "Model Analytics",
        "Measured evaluation results from the saved training run.",
    )
    comparison = metadata.get("model_comparison", {})
    if not comparison:
        st.warning("Train the models with `python -m src.train` to generate evaluation results.")
        return

    render_model_comparison(comparison)
    render_cv_chart(comparison)
    st.subheader("Selected model · held-out test set")
    selected = metadata.get("model_name")
    selected_result = comparison.get(selected, {})
    final_metrics = metadata.get("test_metrics", {})
    metric_names = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall / sensitivity", "recall"),
        ("Specificity", "specificity"),
        ("F1 score", "f1"),
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
    ]
    st.dataframe(
        [
            {
                "Metric": label,
                "Selected model": final_metrics.get(key),
                "Selected base estimator": selected_result.get(key),
            }
            for label, key in metric_names
        ],
        hide_index=True,
        use_container_width=True,
    )
    matrix = final_metrics.get("confusion_matrix")
    if matrix:
        render_confusion_matrix(matrix, "Selected calibrated model · held-out test set")
    left, right = st.columns(2)
    with left:
        render_roc_comparison(comparison)
    with right:
        render_pr_comparison(comparison)
    render_importance(
        metadata.get("test_permutation_importance", []),
        "Permutation importance · held-out test set",
    )
    st.caption(
        "Importance and curve results are exploratory model diagnostics. They do not establish "
        "causality or clinical validity. Held-out data are not used to select or tune models."
    )


def render_explainability(metadata: dict, frame: pd.DataFrame) -> None:
    render_page_header(
        "MODEL TRANSPARENCY",
        "Explainable AI",
        "Inspect global and individual model behavior with clear explanation limits.",
    )
    st.info(
        "Feature contributions describe model behavior for this dataset. They are not causal "
        "effects, clinical reasoning, or evidence that changing a feature changes health."
    )
    if not metadata:
        st.warning("Train a model to enable explainability.")
        return
    feature_names = tuple(metadata.get("feature_names", ()))
    if not feature_names:
        st.warning("The saved model metadata does not list its features.")
        return

    with st.spinner("Calculating global explanation on a reproducible dataset sample..."):
        global_result = get_global_explanation(metadata.get("model_version", ""), feature_names)
    global_rows = global_result.get("importance", [])
    if global_rows:
        render_importance(
            global_rows,
            f"Mean absolute SHAP contribution · {global_result['sample_size']} rows",
        )
        st.caption(f"Explanation method: {global_result['source']}.")
    else:
        st.warning(
            "SHAP explanation was unavailable for this run. Showing saved test-set permutation "
            "importance instead; it is a separate model diagnostic, not a local explanation."
        )
        render_importance(
            metadata.get("test_permutation_importance", []),
            "Permutation importance · held-out test set",
        )
        if global_result.get("fallback_reason"):
            st.caption(global_result["fallback_reason"])

    latest = st.session_state.get("latest_assessment")
    if latest is None:
        st.info("Complete an assessment in this session to see an individual explanation.")
        return
    st.subheader("Individual estimate")
    try:
        explanation = get_local_explanation(latest, metadata, frame)
        rows = sorted(
            explanation["features"],
            key=lambda row: abs(row["contribution"]),
            reverse=True,
        )
        st.caption(f"Method: {explanation['source']}.")
        if explanation["source"] == "SHAP permutation":
            base = float(explanation["base_value"])
            contributions = rows
            figure = go.Figure(go.Waterfall(
                measure=["absolute"] + ["relative"] * len(contributions) + ["total"],
                x=["Base estimate"] + [row["feature"] for row in contributions]
                  + ["Model estimate"],
                y=[base] + [row["contribution"] for row in contributions]
                  + [float(explanation["prediction"])],
                increasing={"marker": {"color": "#14B8A6"}},
                decreasing={"marker": {"color": "#FB7185"}},
                totals={"marker": {"color": "#67E8F9"}},
                connector={"line": {"color": "#64748B"}},
            ))
            figure.update_layout(
                title=f"SHAP contribution waterfall · {len(contributions)} features",
                yaxis_title="Model output scale",
            )
            st.plotly_chart(style_figure(figure, 420), use_container_width=True)
        else:
            render_importance(
                [
                    {"feature": row["feature"], "importance": row["contribution"]}
                    for row in rows
                ],
                "One-feature-at-a-time sensitivity · not additive",
                value_key="importance",
            )
            st.caption(
                "Each bar compares the estimate with one feature replaced by a dataset reference "
                "value. Effects are not additive and do not form a waterfall."
            )
        st.dataframe(
            pd.DataFrame(rows).rename(columns={
                "feature": "Feature",
                "value": "Input value",
                "contribution": "Contribution to model output",
            }),
            hide_index=True,
            use_container_width=True,
        )
        if explanation.get("fallback_reason"):
            st.caption(f"SHAP fallback reason: {explanation['fallback_reason']}")
    except Exception as exc:
        st.error(f"Could not calculate the individual explanation: {exc}")


def render_history_page() -> None:
    render_page_header(
        "LOCAL RECORDS",
        "Patient History",
        "Search and manage assessment records stored on this application instance.",
    )
    rows = fetch_assessments(limit=2000)
    if not rows:
        st.info("No assessments are stored.")
        return
    frame = pd.DataFrame(rows)
    frame["created_at"] = pd.to_datetime(frame["created_at"])
    min_date = frame["created_at"].min().date()
    max_date = frame["created_at"].max().date()
    selected_dates = st.date_input(
        "Assessment date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    search = st.text_input("Search by assessment ID, model, or version")
    filtered = frame.copy()
    if isinstance(selected_dates, date):
        filtered = filtered[filtered["created_at"].dt.date == selected_dates]
    elif isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start, end = selected_dates
        if start is not None and end is not None:
            filtered = filtered[filtered["created_at"].dt.date.between(start, end)]
    if search:
        searchable = (
            filtered["id"].astype(str)
            + " "
            + filtered["model_name"]
            + " "
            + filtered["model_version"]
        )
        filtered = filtered[searchable.str.contains(search, case=False, na=False)]
    filtered = filtered.copy()
    filtered["output"] = filtered["prediction"].map({
        0: "Negative dataset class",
        1: "Positive dataset class",
    })
    display = filtered.rename(columns={
        "id": "ID",
        "created_at": "Assessment date",
        "model_name": "Model",
        "model_version": "Version",
        "probability": "Estimated probability",
        "output": "Model output",
    })
    st.dataframe(
        display[["ID", "Assessment date", "Model", "Version", "Estimated probability", "Model output"]],
        hide_index=True,
        use_container_width=True,
    )
    if filtered.empty:
        st.info("No records match the selected filters.")
        return
    ids = filtered["id"].astype(int).tolist()
    selected_id = st.selectbox("Assessment details", ids)
    selected_row = next(row for row in rows if row["id"] == selected_id)
    if selected_row["patient_input"] is not None:
        with st.expander("Input details (saved with consent)"):
            st.json(selected_row["patient_input"])
    else:
        st.caption("Input values were not retained; only the estimate and model details are available.")

    st.divider()
    st.subheader("Delete an assessment")
    confirm = st.checkbox(f"Confirm permanent deletion of assessment #{selected_id}")
    if st.button("Delete selected assessment", disabled=not confirm):
        try:
            if delete_assessment(selected_id):
                st.success(f"Assessment #{selected_id} deleted.")
                st.rerun()
            else:
                st.warning("The selected assessment was not found.")
        except Exception as exc:
            st.error(f"Assessment could not be deleted: {exc}")


def render_reports_page() -> None:
    render_page_header(
        "DOCUMENT CENTER",
        "Reports",
        "Generate a downloadable summary for an assessment with available input values.",
    )
    options: dict[str, tuple[dict, dict, str | int]] = {}
    latest = st.session_state.get("latest_assessment")
    if latest:
        options[f"This session · assessment #{latest['id']}"] = (
            latest["values"], latest["result"], latest["id"]
        )
    for row in fetch_assessments(limit=500):
        if row["patient_input"] is not None:
            options[f"Saved · assessment #{row['id']} · {row['created_at']}"] = (
                row["patient_input"],
                {
                    "probability": row["probability"],
                    "prediction": row["prediction"],
                    "model_name": row["model_name"],
                    "model_version": row["model_version"],
                    "explanation_summary": (
                        "The estimate reflects associations learned from the training dataset, "
                        "not individual medical causation."
                    ),
                },
                row["id"],
            )
    if not options:
        st.info(
            "No assessment with available input values can be reported. New assessments can "
            "be included when you consent to local input storage, or reported during their session."
        )
        return
    selected = st.selectbox("Choose an assessment", list(options))
    if st.button("Prepare PDF report", type="primary"):
        try:
            values, result, assessment_id = options[selected]
            with st.spinner("Preparing the PDF report..."):
                path = generate_report(values, result, assessment_id)
                st.session_state["report_download"] = {
                    "name": path.name,
                    "bytes": path.read_bytes(),
                }
            st.success("Report is ready to download.")
        except Exception as exc:
            st.error(f"Report could not be generated: {exc}")
    download = st.session_state.get("report_download")
    if download:
        st.download_button(
            "Download assessment PDF",
            download["bytes"],
            file_name=download["name"],
            mime="application/pdf",
            use_container_width=True,
        )
    st.info(DISCLAIMER)


def render_settings_page(purged_at_startup: int) -> None:
    render_page_header(
        "PRIVACY & PREFERENCES",
        "Settings",
        "Review local assessment storage and retention behavior.",
    )
    st.subheader("Assessment data retention")
    if DATA_RETENTION_DAYS == 0:
        st.write("Automatic retention cleanup is disabled.")
    else:
        st.write(f"Records older than **{DATA_RETENTION_DAYS} days** are purged at startup.")
    st.caption("Configure with `DATA_RETENTION_DAYS` in the environment. Zero disables automatic purge.")
    st.metric("Expired records removed at app startup", purged_at_startup)
    st.write(
        "Patient input storage is optional and requires consent on the assessment form. "
        "Without consent, input values are not stored; model estimate and version are still "
        "kept in local assessment history."
    )
    confirm = st.checkbox("Confirm purge of records past the configured retention window")
    if st.button("Purge expired records now", disabled=not confirm):
        try:
            removed = purge_expired_assessments(DATA_RETENTION_DAYS)
            st.success(f"Removed {removed} expired assessment record(s).")
        except Exception as exc:
            st.error(f"Expired records could not be purged: {exc}")


try:
    purged_at_startup = initialize_storage()
    dataset, dataset_profile = get_dataset(str(DATA_PATH))
    model_metadata = read_model_metadata()
except Exception as exc:
    st.error(f"HeartCare AI could not initialize: {exc}")
    st.stop()

page = render_sidebar()
if page == "Overview":
    render_overview(dataset_profile, model_metadata)
elif page == "Patient Assessment":
    render_assessment_page()
elif page == "Risk Analysis":
    render_risk_page()
elif page == "Model Analytics":
    render_model_analytics(model_metadata)
elif page == "Explainable AI":
    render_explainability(model_metadata, dataset)
elif page == "Patient History":
    render_history_page()
elif page == "Reports":
    render_reports_page()
elif page == "Multi-Dataset Analytics":
    render_multi_dataset_page()
elif page == "Settings":
    render_settings_page(purged_at_startup)
elif page == "About":
    render_page_header(
        "PROJECT INFORMATION",
        "About HeartCare AI",
        "An educational, explainable heart-disease risk assessment prototype.",
    )
    st.warning(DISCLAIMER)
    st.write(
        "Model results are based on small historical datasets. Data source details, "
        "harmonization choices, overlap checks, and external validation results are "
        "available in Multi-Dataset Analytics and the project README."
    )

"""Multi-dataset analytics page."""

import json

import plotly.graph_objects as go
import streamlit as st

from src.dataset_manager import load_datasets
from src.external_validation import RESULTS_PATH, run_multi_dataset_experiments


def render_multi_dataset_page() -> None:
    st.title("Multi-Dataset Analytics")
    st.markdown(
        '<p class="hc-subtitle">Explore source populations, harmonization, and measured model '
        "generalization without treating historical cohorts as interchangeable.</p>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Cross-source analyses are exploratory. They are not clinical validation; "
        "site and cohort differences limit direct comparisons."
    )
    if st.button("Load datasets / refresh source profiles", type="primary"):
        try:
            with st.spinner("Loading local data and official UCI archives..."):
                loaded, profiles = load_datasets()
            st.session_state["multi_dataset_data"] = loaded
            st.session_state["multi_dataset_profiles"] = profiles
            st.success("All available datasets loaded and profiled.")
        except Exception as exc:
            st.error(f"Could not load datasets: {exc}")

    datasets = st.session_state.get("multi_dataset_data")
    profiles = st.session_state.get("multi_dataset_profiles")
    if not datasets or not profiles:
        st.info("Load datasets to inspect counts, source metadata, missingness, and overlaps.")
        return

    dataset_names = list(datasets)
    selected = st.selectbox("Dataset selection", dataset_names)
    site_profile = profiles["datasets"][selected]
    frame = datasets[selected]
    first, second, third, fourth = st.columns(4)
    first.metric("Records received", site_profile["records_received"])
    second.metric("Usable records", site_profile["records_after_duplicate_removal"])
    third.metric("Duplicate rows removed", site_profile["duplicate_rows_removed"])
    fourth.metric(
        "Missing feature values",
        sum(site_profile["missing_values_after_range_validation"].values()),
    )

    st.subheader("Source and dataset comparison")
    overview = [
        {
            "Dataset": name,
            "Source": metadata["source"],
            "Site": metadata["site"],
            "Records": metadata["records_after_duplicate_removal"],
            "Duplicates removed": metadata["duplicate_rows_removed"],
            "Missing feature values": sum(metadata["missing_values_after_range_validation"].values()),
            "Target 0": metadata["target_distribution"].get("0", 0),
            "Target 1": metadata["target_distribution"].get("1", 0),
        }
        for name, metadata in profiles["datasets"].items()
    ]
    st.dataframe(overview, hide_index=True, use_container_width=True)
    counts = frame["target"].value_counts().reindex([0, 1], fill_value=0)
    class_figure = go.Figure(go.Bar(
        x=["No detected disease", "Disease present"],
        y=counts.tolist(),
        marker_color=["#67E8F9", "#14B8A6"],
    ))
    class_figure.update_layout(
        title=f"Class distribution — {selected}",
        yaxis_title="Records",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#DDE6EF"},
    )
    st.plotly_chart(class_figure, use_container_width=True)

    st.subheader("Missing value analysis")
    missing = site_profile["missing_values_after_range_validation"]
    st.dataframe(
        [{"Feature": feature, "Missing values": count} for feature, count in missing.items()],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Range-invalid values and source sentinel codes are represented as missing; "
        "counts are documented per dataset."
    )
    source_data = profiles["source_metadata"]
    source_identifier = site_profile["source"]
    if source_identifier in source_data:
        st.subheader("Dataset provenance")
        st.json(source_data[source_identifier])
    elif selected == "existing_cleveland":
        st.write("Source: preserved project file `heart.csv`; Cleveland-derived data.")

    st.subheader("Cross-dataset overlap")
    overlap_entries = [
        {"Dataset pair": pair, **details}
        for pair, details in profiles["cross_dataset_overlaps"].items()
    ]
    if overlap_entries:
        st.dataframe(overlap_entries, hide_index=True, use_container_width=True)
    else:
        st.write("No exact complete-feature overlap detected. This does not prove independence.")

    if st.button("Run A–D evaluation experiments"):
        try:
            with st.spinner("Running fixed-model, no-external-tuning evaluations..."):
                results = run_multi_dataset_experiments(datasets, profiles)
            st.session_state["multi_dataset_results"] = results
            st.success("Experiments completed. Full results saved in reports/multi_dataset_results.json.")
        except Exception as exc:
            st.error(f"Experiment run failed: {exc}")

    results = st.session_state.get("multi_dataset_results")
    if results is None and RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if not results:
        return
    experiment_c = results["experiments"]["C_individual_dataset_out_of_fold_comparison"]
    st.subheader("Cross-dataset performance comparison")
    comparison = []
    for name, metrics in experiment_c.items():
        if metrics.get("status") == "not_evaluable":
            continue
        comparison.append({
            "Dataset": name,
            "Evaluation": metrics.get("evaluation_type", "out-of-fold"),
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall / sensitivity": metrics["recall"],
            "Specificity": metrics["specificity"],
            "F1": metrics["f1"],
            "ROC-AUC": metrics["roc_auc"],
            "PR-AUC": metrics["pr_auc"],
            "Brier": metrics["calibration"]["brier_score"],
        })
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    external = results["experiments"]["B_cleveland_hungarian_external_validation"]["external_sites"]
    st.subheader("Experiment B — external site validation")
    st.dataframe(
        [{"Dataset": name, **metrics} for name, metrics in external.items()],
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Dataset-wise confusion matrices")
    st.dataframe(
        [
            {
                "Dataset": name,
                "TN": metrics["confusion_matrix"][0][0],
                "FP": metrics["confusion_matrix"][0][1],
                "FN": metrics["confusion_matrix"][1][0],
                "TP": metrics["confusion_matrix"][1][1],
            }
            for name, metrics in experiment_c.items()
            if metrics.get("confusion_matrix")
        ],
        hide_index=True,
        use_container_width=True,
    )
    selected_metrics = experiment_c.get(selected)
    if selected_metrics and selected_metrics.get("confusion_matrix"):
        tn, fp = selected_metrics["confusion_matrix"][0]
        fn, tp = selected_metrics["confusion_matrix"][1]
        st.write(f"**{selected} — out-of-fold:** TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        matrix_figure = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            colorscale=[[0, "#1B293B"], [1, "#14B8A6"]],
            text=[[tn, fp], [fn, tp]],
            texttemplate="%{text}",
            showscale=False,
        ))
        matrix_figure.update_layout(
            title="Out-of-fold confusion matrix",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#DDE6EF"},
        )
        st.plotly_chart(matrix_figure, use_container_width=True)
    st.info(
        "The local CSV’s target/category encodings were normalized in memory. "
        "Statlog exactly overlaps UCI Cleveland in this data check and is not an independent cohort."
    )

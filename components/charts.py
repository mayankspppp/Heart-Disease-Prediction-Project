"""Plotly charts used by the dashboard and model analytics pages."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


TEAL = "#14B8A6"
CYAN = "#67E8F9"
MUTED = "#9BA9BA"


def style_figure(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#DDE6EF", "family": "Inter, sans-serif"},
        margin={"l": 22, "r": 18, "t": 42, "b": 24},
        legend={"bgcolor": "rgba(0,0,0,0)"},
        xaxis={"gridcolor": "rgba(148,163,184,.12)", "zerolinecolor": "rgba(148,163,184,.18)"},
        yaxis={"gridcolor": "rgba(148,163,184,.12)", "zerolinecolor": "rgba(148,163,184,.18)"},
    )
    return figure


def render_assessment_activity(rows: list[dict]) -> None:
    if not rows:
        st.info("Assessment activity will appear here after assessments are recorded.")
        return
    data = pd.DataFrame(rows)
    data["date"] = pd.to_datetime(data["created_at"]).dt.date
    daily = data.groupby("date").size().reset_index(name="assessments")
    figure = go.Figure(go.Scatter(
        x=daily["date"], y=daily["assessments"], mode="lines+markers",
        line={"color": TEAL, "width": 3}, marker={"color": CYAN, "size": 7},
        fill="tozeroy", fillcolor="rgba(20,184,166,.10)",
    ))
    figure.update_layout(title="Assessment activity", yaxis_title="Assessments", xaxis_title=None)
    st.plotly_chart(style_figure(figure, 300), use_container_width=True)


def render_class_distribution(distribution: dict) -> None:
    categories = [("No detected disease", 0), ("Disease present", 1)]
    figure = go.Figure(go.Bar(
        x=[name for name, _ in categories],
        y=[int(distribution.get(value, distribution.get(str(value), 0))) for _, value in categories],
        marker_color=[CYAN, TEAL], marker_line_width=0,
    ))
    figure.update_layout(title="Training dataset class distribution", yaxis_title="Records")
    st.plotly_chart(style_figure(figure, 300), use_container_width=True)


def render_model_comparison(comparison: dict) -> None:
    if not comparison:
        st.info("Model evaluation metrics are not available yet.")
        return
    names = list(comparison)
    metrics = [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall", "recall"), ("F1", "f1")]
    figure = go.Figure()
    colors = [TEAL, CYAN, "#8B9EFF", "#E9A8FF"]
    for color, (label, key) in zip(colors, metrics):
        figure.add_bar(name=label, x=names, y=[comparison[name].get(key) for name in names],
                       marker_color=color)
    figure.update_layout(title="Model comparison · held-out test set", barmode="group",
                         yaxis_title="Score", yaxis_range=[0, 1])
    st.plotly_chart(style_figure(figure, 360), use_container_width=True)


def render_confusion_matrix(matrix: list[list[int]], title: str) -> None:
    figure = go.Figure(go.Heatmap(
        z=matrix, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
        text=matrix, texttemplate="%{text}", colorscale=[[0, "#1B293B"], [1, TEAL]],
        showscale=False,
    ))
    figure.update_layout(title=title, xaxis_title=None, yaxis_title=None)
    st.plotly_chart(style_figure(figure, 330), use_container_width=True)


def render_roc_curve(curve: dict, auc: float, title: str) -> None:
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=curve["false_positive_rate"], y=curve["true_positive_rate"],
        mode="lines", name=f"ROC-AUC {auc:.3f}",
        line={"color": TEAL, "width": 3},
    ))
    figure.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance",
        line={"color": MUTED, "dash": "dash"},
    ))
    figure.update_layout(title=title, xaxis_title="False positive rate",
                         yaxis_title="True positive rate")
    st.plotly_chart(style_figure(figure, 330), use_container_width=True)


def render_roc_comparison(comparison: dict) -> None:
    figure = go.Figure()
    for name, result in comparison.items():
        curve = result.get("roc_curve")
        if curve:
            figure.add_trace(go.Scatter(
                x=curve["false_positive_rate"],
                y=curve["true_positive_rate"],
                mode="lines",
                name=f"{name} · AUC {result['roc_auc']:.3f}",
            ))
    if not figure.data:
        st.info("ROC curve coordinates are not present. Retrain to refresh model metadata.")
        return
    figure.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance",
        line={"color": MUTED, "dash": "dash"},
    ))
    figure.update_layout(
        title="ROC curves · held-out test set",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
    )
    st.plotly_chart(style_figure(figure, 360), use_container_width=True)


def render_pr_curve(curve: dict, title: str) -> None:
    figure = go.Figure(go.Scatter(
        x=curve["recall"], y=curve["precision"], mode="lines",
        line={"color": CYAN, "width": 3},
    ))
    figure.update_layout(title=title, xaxis_title="Recall", yaxis_title="Precision",
                         xaxis_range=[0, 1], yaxis_range=[0, 1])
    st.plotly_chart(style_figure(figure, 330), use_container_width=True)


def render_pr_comparison(comparison: dict) -> None:
    figure = go.Figure()
    for name, result in comparison.items():
        curve = result.get("precision_recall_curve")
        if curve:
            figure.add_trace(go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                mode="lines",
                name=f"{name} · AP {result['pr_auc']:.3f}",
            ))
    if not figure.data:
        st.info(
            "Precision-recall curve coordinates are not present. "
            "Retrain to refresh model metadata."
        )
        return
    figure.update_layout(
        title="Precision-recall curves · held-out test set",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1],
    )
    st.plotly_chart(style_figure(figure, 360), use_container_width=True)


def render_importance(rows: list[dict], title: str, value_key: str = "importance") -> None:
    if not rows:
        st.info("Feature importance data is not available.")
        return
    ordered = sorted(rows, key=lambda item: item.get(value_key, 0))[-12:]
    figure = go.Figure(go.Bar(
        x=[item.get(value_key, 0) for item in ordered],
        y=[item["feature"] for item in ordered], orientation="h",
        marker_color=TEAL,
        error_x={"type": "data", "array": [item.get("std", 0) for item in ordered]},
    ))
    figure.update_layout(title=title, xaxis_title=value_key.replace("_", " ").title())
    st.plotly_chart(style_figure(figure, max(320, 28 * len(ordered))), use_container_width=True)

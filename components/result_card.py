"""Risk-estimate presentation without clinical categorization."""

import plotly.graph_objects as go
import streamlit as st


def render_result_card(result: dict) -> None:
    probability = float(result["probability"])
    left, right = st.columns([1, 1.5])
    with left:
        st.metric("Model-estimated probability", f"{probability:.1%}")
        st.write(
            "**Model output:** "
            + ("Positive dataset class" if result["prediction"] else "Negative dataset class")
        )
        st.caption(f"{result['model_name']} · version {result['model_version']}")
    with right:
        figure = go.Figure(go.Pie(
            values=[probability, 1 - probability],
            labels=["Estimated probability", "Remainder"],
            hole=0.76,
            sort=False,
            direction="clockwise",
            marker={"colors": ["#14B8A6", "#26364A"]},
            textinfo="none",
            hovertemplate="%{label}<extra></extra>",
        ))
        figure.update_layout(
            height=230,
            margin={"l": 20, "r": 20, "t": 10, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            annotations=[{
                "text": f"{probability:.1%}",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 28, "color": "#F4F7FB"},
            }],
        )
        st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
    st.warning(
        "This is a model probability for a dataset label, not a clinically validated "
        "risk category or diagnosis. It may not generalize to other populations."
    )

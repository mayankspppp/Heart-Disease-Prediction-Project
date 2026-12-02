"""Small metric-card renderer for actual application values."""

import html

import streamlit as st


def render_metric_cards(cards: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(cards))
    for column, (label, value, note) in zip(columns, cards):
        column.markdown(
            f'<div class="hc-card"><div class="hc-card-label">{html.escape(label)}</div>'
            f'<div class="hc-card-value">{html.escape(value)}</div>'
            f'<div class="hc-card-note">{html.escape(note)}</div></div>',
            unsafe_allow_html=True,
        )

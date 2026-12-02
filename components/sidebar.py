"""Sidebar branding and page navigation."""

import streamlit as st


PAGES = [
    "Overview",
    "Patient Assessment",
    "Risk Analysis",
    "Model Analytics",
    "Explainable AI",
    "Patient History",
    "Reports",
    "Multi-Dataset Analytics",
    "Settings",
    "About",
]

ICONS = {
    "Overview": "◈",
    "Patient Assessment": "♡",
    "Risk Analysis": "⌁",
    "Model Analytics": "▥",
    "Explainable AI": "✳",
    "Patient History": "▤",
    "Reports": "▧",
    "Multi-Dataset Analytics": "◉",
    "Settings": "⚙",
    "About": "ⓘ",
}


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="hc-brand">
              <div class="hc-brand-mark">+</div>
              <div><div class="hc-brand-title">HeartCare AI</div>
              <div class="hc-brand-caption">INTELLIGENT HEART HEALTH</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("WORKSPACE")
        page = st.radio(
            "Navigation",
            PAGES,
            format_func=lambda item: f"{ICONS[item]}   {item}",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Educational prototype · Not a diagnostic tool")
        return page

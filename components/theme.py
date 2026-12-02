"""HeartCare AI visual theme."""

import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --hc-bg: #0B1220;
            --hc-card: #151F30;
            --hc-card-soft: #1B293B;
            --hc-teal: #14B8A6;
            --hc-cyan: #67E8F9;
            --hc-text: #F4F7FB;
            --hc-muted: #9BA9BA;
            --hc-border: rgba(148, 163, 184, .16);
        }
        html, body, [data-testid="stAppViewContainer"] {
            background: radial-gradient(ellipse at 75% -15%, #173349 0%, transparent 42%),
                        var(--hc-bg);
            color: var(--hc-text);
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1440px;
            padding: 2rem 2.5rem 3rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101B2B 0%, #0E1725 100%);
            border-right: 1px solid var(--hc-border);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: var(--hc-muted);
        }
        [data-testid="stRadio"] label {
            border-radius: 10px;
            padding: .48rem .7rem;
            transition: background .18s ease, color .18s ease;
        }
        [data-testid="stRadio"] label > div:first-child { display: none; }
        [data-testid="stRadio"] label:hover { background: rgba(20, 184, 166, .09); }
        [data-testid="stRadio"] label:has(input:checked) {
            background: rgba(20, 184, 166, .15);
            color: #E8FFFC;
            box-shadow: inset 3px 0 0 var(--hc-teal);
        }
        [data-testid="stRadio"] label p { font-weight: 550; }
        h1, h2, h3 { letter-spacing: -.035em; color: var(--hc-text); }
        h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; }
        h2 { margin-top: 1.25rem !important; }
        p, label, [data-testid="stCaptionContainer"] { color: var(--hc-muted); }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(21, 31, 48, .98), rgba(24, 39, 57, .94));
            border: 1px solid var(--hc-border);
            border-radius: 16px;
            padding: 1rem 1.15rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, .14);
            transition: transform .18s ease, border-color .18s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(20, 184, 166, .38);
        }
        [data-testid="stMetricLabel"] p { color: var(--hc-muted); font-size: .82rem; }
        [data-testid="stMetricValue"] { color: var(--hc-text); font-weight: 700; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(21, 31, 48, .78);
            border-color: var(--hc-border) !important;
            border-radius: 16px;
        }
        div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
        textarea, [data-testid="stDateInput"] input {
            background: #101A29;
            border-color: rgba(148, 163, 184, .24);
            border-radius: 10px;
        }
        [data-testid="stForm"] {
            background: rgba(21, 31, 48, .62);
            border: 1px solid var(--hc-border);
            border-radius: 18px;
            padding: 1rem 1.25rem;
        }
        .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
            border-radius: 10px;
            border: 1px solid rgba(20, 184, 166, .38);
            background: linear-gradient(110deg, #0E9F91, #14B8A6);
            color: #062523;
            font-weight: 700;
            transition: transform .18s ease, filter .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--hc-border);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        .hc-eyebrow {
            color: var(--hc-teal); text-transform: uppercase; letter-spacing: .14em;
            font-weight: 750; font-size: .72rem; margin-bottom: .35rem;
        }
        .hc-subtitle { color: var(--hc-muted); font-size: 1.08rem; margin-top: -.5rem; }
        .hc-brand {
            display:flex; align-items:center; gap:.75rem; padding:.45rem .35rem 1.2rem;
        }
        .hc-brand-mark {
            width:42px;height:42px;border-radius:14px;display:grid;place-items:center;
            color:#062523;background:linear-gradient(145deg,#67E8F9,#14B8A6);
            font-size:1.28rem;font-weight:900;box-shadow:0 6px 24px rgba(20,184,166,.2);
        }
        .hc-brand-title { color:#F4F7FB;font-weight:800;font-size:1.1rem;line-height:1.1; }
        .hc-brand-caption { color:#9BA9BA;font-size:.72rem;margin-top:.25rem; }
        .hc-card {
            border:1px solid var(--hc-border); border-radius:16px;
            background:linear-gradient(145deg,rgba(21,31,48,.98),rgba(24,39,57,.92));
            padding:1.1rem 1.2rem; min-height:116px;
        }
        .hc-card-label { color:#9BA9BA;font-size:.82rem;margin-bottom:.65rem; }
        .hc-card-value { color:#F4F7FB;font-size:1.7rem;font-weight:750;line-height:1.15; }
        .hc-card-note { color:#8B9AAF;font-size:.75rem;margin-top:.45rem; }
        @media (max-width: 800px) {
            [data-testid="stAppViewContainer"] .main .block-container { padding: 1.3rem 1rem 2rem; }
            .hc-card { min-height: 100px; }
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
                gap: .75rem;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 calc(50% - .75rem) !important;
                min-width: calc(50% - .75rem) !important;
            }
        }
        @media (max-width: 520px) {
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

"""
dashboard_app.py — the standalone HTML dashboard, served inside Streamlit.

Run:  streamlit run dashboard_app.py

It renders dashboard/index.html (the same file you can open in a browser)
full-bleed, with no Streamlit chrome. All charts are drawn by the page's own
canvas code, so nothing is recomputed and no numbers are re-typed here.
"""
from __future__ import annotations

import pathlib

import streamlit as st
from streamlit.components.v1 import html

BASE = pathlib.Path(__file__).resolve().parent
HTML_PATH = BASE / "dashboard" / "index.html"

st.set_page_config(
    page_title="Quant Desk | HRP — Amirhossein Hajighorbani",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# strip Streamlit's padding so the page fills the viewport
st.markdown(
    """
    <style>
      #MainMenu, header, footer {visibility: hidden;}
      .block-container {padding: 0 !important; max-width: 100% !important;}
      iframe {display: block; width: 100%; border: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

if not HTML_PATH.exists():
    st.error(
        "dashboard/index.html not found. Keep the dashboard/ folder next to this script."
    )
    st.stop()

html(HTML_PATH.read_text(encoding="utf-8"), height=5200, scrolling=True)

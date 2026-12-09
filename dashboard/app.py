"""Dashboard Streamlit du projet LLM-Enhanced Quantitative Trading.

Lancement : uv run streamlit run dashboard/app.py
"""
from __future__ import annotations

import common
import streamlit as st

st.set_page_config(page_title="LLM Quant", layout="wide", initial_sidebar_state="expanded")

pages = [
    st.Page("views/overview.py", title="Vue d'ensemble", url_path="vue-ensemble", default=True),
    st.Page("views/portfolio.py", title="Portefeuille actuel", url_path="portefeuille"),
    st.Page("views/companies.py", title="Entreprises", url_path="entreprises"),
    st.Page("views/lab.py", title="Laboratoire", url_path="laboratoire"),
    st.Page("views/events.py", title="Étude d'événement", url_path="evenements"),
    st.Page("views/method.py", title="Méthode", url_path="methode"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("**LLM-Enhanced Quantitative Trading**  \nMaster 222 · Paris Dauphine")
    names = common.universe_names()
    if st.session_state.get("universe") not in names:
        st.session_state["universe"] = common.universe()
    st.selectbox("Univers", names, format_func=common.universe_label, key="universe")
    if common.scores().empty:
        st.caption(f"Notes LLM absentes : `{common.CMD_SCORE}`")
    rets = common.returns()
    if rets is not None:
        st.caption(f"Backtest : {common.fr_date(rets.index.min())} → {common.fr_date(rets.index.max())}")

nav.run()

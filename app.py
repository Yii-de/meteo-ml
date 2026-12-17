"""Meteo ML web app (owned by Member 5). Run: streamlit run app.py

Two pages share the selected place (`st.session_state["location"]`):
- pages/forecast.py: weather forecast for end users, for any place.
- pages/model_check.py: walk-forward evaluation of every model, to verify the forecast can be trusted.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Meteo ML · Dự báo thời tiết", page_icon="🌤️", layout="wide")
page = st.navigation(
    [
        st.Page("pages/forecast.py", title="Dự báo thời tiết", icon="🌤️", default=True),
        st.Page("pages/model_check.py", title="Kiểm chứng mô hình", icon="📊"),
    ]
)
page.run()

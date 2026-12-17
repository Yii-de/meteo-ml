"""Streamlit widgets shared by the app pages (owned by Member 5)."""

from __future__ import annotations

import streamlit as st

from meteo.locations import Location, config_locations, search_locations, with_location


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_search(query: str) -> list[Location]:
    return search_locations(query)


def location_picker(cfg: dict) -> tuple[Location, dict, str]:
    """Sidebar place picker shared by every page: config cities, places searched before, and a search box.

    The chosen place lives in `st.session_state["location"]`, so switching page keeps it. Returns the place,
    a config that contains it, and its city key for the pipeline functions.
    """
    state = st.session_state
    presets = config_locations(cfg)
    recent = state.setdefault("recent_locations", [])
    options = presets + [loc for loc in recent if loc not in presets]
    current = state.get("location")
    if current not in options:
        current = presets[0]

    side = st.sidebar
    side.header("📍 Địa điểm")
    chosen = side.selectbox("Địa điểm", options, index=options.index(current), format_func=lambda loc: loc.label)
    state["location"] = chosen

    query = side.text_input("Tìm địa điểm khác", placeholder="Ví dụ: Huế, Sa Pa, Tokyo…")
    if query.strip():
        try:
            found = cached_search(query)
        except Exception as exc:  # network or API error: keep the page usable with the current place
            side.error(f"Không tìm được địa điểm ({type(exc).__name__}).")
            found = []
        else:
            if not found:
                side.caption("Không tìm thấy địa điểm nào.")
        if found:
            pick = side.selectbox("Kết quả", found, format_func=lambda loc: loc.label)
            if side.button("Chọn địa điểm này", type="primary"):
                if pick not in recent:
                    recent.append(pick)
                state["location"] = pick
                st.rerun()

    new_cfg, key = with_location(cfg, chosen)
    return chosen, new_cfg, key

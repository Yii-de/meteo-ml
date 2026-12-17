"""Search any place and use it like a configured city (owned by Member 5).

A searched place is added to a *copy* of the config at run time (`with_location`), so every existing
function that takes a city key (`load_weather`, `run_all`, `live_forecast`) works for it unchanged and its
history is cached per coordinates. `config.yaml` itself is never modified.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from meteo.data import _get_json_with_retry

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float
    detail: str = ""  # region and country, for display
    timezone: str = "UTC"

    @property
    def key(self) -> str:
        """City key for config and cache files; built from rounded coordinates so it is stable and file-safe."""
        return f"loc_{self.lat:.3f}_{self.lon:.3f}".replace("-", "m").replace(".", "d")  # e.g. loc_16d462_107d595

    @property
    def label(self) -> str:
        return f"{self.name}, {self.detail}" if self.detail else self.name


def config_locations(cfg: dict) -> list[Location]:
    """The cities of `config.yaml` as Locations (`city_key` maps them back to their configured keys)."""
    return [
        Location(c["name"], float(c["lat"]), float(c["lon"]), "", c.get("timezone", "UTC"))
        for c in cfg["cities"].values()
    ]


def search_locations(query: str, count: int = 8, language: str = "vi") -> list[Location]:
    """Places matching `query` from the Open-Meteo Geocoding API (empty list if none or query too short)."""
    query = query.strip()
    if len(query) < 2:
        return []
    params = {"name": query, "count": count, "language": language, "format": "json"}
    payload = _get_json_with_retry(params, max_retries=2, url=GEOCODING_URL)
    out = []
    for r in payload.get("results") or []:
        detail = ", ".join(p for p in (r.get("admin1"), r.get("country")) if p and p != r.get("name"))
        out.append(Location(r["name"], float(r["latitude"]), float(r["longitude"]), detail, r.get("timezone") or "UTC"))
    return out


def city_key(cfg: dict, loc: Location) -> str:
    """Configured key if `loc` is one of the config cities (same coordinates), else its coordinate key."""
    for key, c in cfg["cities"].items():
        if abs(float(c["lat"]) - loc.lat) < 1e-6 and abs(float(c["lon"]) - loc.lon) < 1e-6:
            return key
    return loc.key


def with_location(cfg: dict, loc: Location) -> tuple[dict, str]:
    """Copy of `cfg` that also contains `loc` as a city, and the city key to pass to the pipeline."""
    key = city_key(cfg, loc)
    if key in cfg["cities"]:
        return cfg, key
    out = copy.deepcopy(cfg)
    out["cities"][key] = {"name": loc.label, "lat": loc.lat, "lon": loc.lon, "timezone": loc.timezone}
    return out, key

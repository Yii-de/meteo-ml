import pytest

import meteo.data as data_mod
from meteo.locations import (
    GEOCODING_URL,
    Location,
    city_key,
    config_locations,
    search_locations,
    with_location,
)
from meteo.pipeline import load_config
from tests.test_data import _FakeResponse

HUE = {
    "name": "Huế",
    "latitude": 16.4619,
    "longitude": 107.59546,
    "country": "Việt Nam",
    "admin1": "Thừa Thiên Huế",
    "timezone": "Asia/Bangkok",
}


def test_search_locations_parses_geocoding_results(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(url=url, **params)
        return _FakeResponse(payload={"results": [HUE, {"name": "Tokyo", "latitude": 35.69, "longitude": 139.69}]})

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    hue, tokyo = search_locations("  Huế ")

    assert seen["url"] == GEOCODING_URL and seen["name"] == "Huế"
    assert hue == Location("Huế", 16.4619, 107.59546, "Thừa Thiên Huế, Việt Nam", "Asia/Bangkok")
    assert hue.label == "Huế, Thừa Thiên Huế, Việt Nam"
    assert tokyo.label == "Tokyo" and tokyo.timezone == "UTC"


def test_search_locations_handles_no_results_and_short_queries(monkeypatch):
    monkeypatch.setattr(data_mod.requests, "get", lambda url, params, timeout: _FakeResponse(payload={}))
    assert search_locations("zzzxqq") == []
    assert search_locations("a") == []  # too short: no request at all


def test_search_locations_handles_null_results_and_timezone(monkeypatch):
    payload = {"results": [{**HUE, "timezone": None}]}
    monkeypatch.setattr(data_mod.requests, "get", lambda url, params, timeout: _FakeResponse(payload=payload))
    assert search_locations("Huế")[0].timezone == "UTC"
    monkeypatch.setattr(data_mod.requests, "get", lambda url, params, timeout: _FakeResponse(payload={"results": None}))
    assert search_locations("Huế") == []


def test_location_key_is_stable_and_file_safe():
    key = Location("Huế", 16.4619, 107.59546).key
    assert key == Location("Hue", 16.46190001, 107.5954601).key
    assert key == "loc_16d462_107d595"
    assert Location("Rio", -22.9, -43.2).key != Location("x", 22.9, 43.2).key


def test_with_location_adds_a_place_to_a_copy_of_the_config():
    cfg = load_config()
    hue = Location("Huế", 16.4619, 107.59546, "Việt Nam", "Asia/Bangkok")
    new_cfg, key = with_location(cfg, hue)

    assert key == hue.key and key not in cfg["cities"], "config.yaml dict must not change"
    assert new_cfg["cities"][key] == {"name": hue.label, "lat": hue.lat, "lon": hue.lon, "timezone": "Asia/Bangkok"}
    assert set(cfg["cities"]) < set(new_cfg["cities"])


@pytest.mark.parametrize("city", ["hanoi", "dalat"])
def test_config_cities_keep_their_configured_key(city):
    cfg = load_config()
    loc = {loc.name: loc for loc in config_locations(cfg)}[cfg["cities"][city]["name"]]
    assert city_key(cfg, loc) == city
    same_cfg, key = with_location(cfg, loc)
    assert same_cfg is cfg and key == city

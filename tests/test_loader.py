"""Unit tests for scenario JSON files and src/loader.py validation."""

from __future__ import annotations

import copy

import pytest

from src import config
from src.loader import (
    ScenarioValidationError,
    list_scenarios,
    load_all_scenarios,
    load_scenario,
    load_scenario_dict,
    parse_hhmm,
)


def _valid_payload() -> dict:
    """Return a minimal valid scenario payload for mutation tests."""
    return {
        "scenario_id": "test_scene",
        "title": "Test patrol",
        "property": "Greenfield Estate",
        "date": "2026-03-14",
        "frames": [
            {
                "frame_id": 1,
                "timestamp": "12:00",
                "description": "Garage clear.",
                "objects": [],
                "telemetry": {
                    "time": "12:00",
                    "zone": "garage",
                    "lat": 18.52,
                    "lon": 73.85,
                    "altitude_m": 20.0,
                    "battery_pct": 85.0,
                    "dock_status": "airborne",
                },
            }
        ],
    }


def test_all_six_scenarios_load_and_validate() -> None:
    """All 6 built-in scenario JSON files exist, validate, and avoid 'loitering' giveaway."""
    paths = list_scenarios(config.SCENARIOS_DIR)
    assert len(paths) == 6
    scenarios = load_all_scenarios(config.SCENARIOS_DIR)
    expected_ids = {
        "01_normal_day",
        "02_midnight_loiterer",
        "03_low_battery_altitude",
        "04_delivery_false_positive",
        "05_restricted_zone_breach",
        "06_daytime_loiterer_no_vehicle",
    }
    assert set(scenarios.keys()) == expected_ids
    for scenario in scenarios.values():
        assert 15 <= len(scenario.frames) <= 30
        for frame in scenario.frames:
            for obj in frame.objects:
                assert "loitering" not in obj.activity.lower()


def test_scenario_04_has_four_delivery_frames() -> None:
    """Scenario 04 keeps courier and van at main_gate for 4 consecutive daytime frames."""
    scenario = load_scenario(config.SCENARIOS_DIR / "04_delivery_false_positive.json")
    courier_frames = [
        f.timestamp
        for f in scenario.frames
        if any(o.label == "person_courier_uniform" and o.zone == "main_gate" for o in f.objects)
    ]
    assert courier_frames == ["11:04", "11:05", "11:06", "11:07"]


def test_scenario_03_uses_outer_perimeter_for_off_path() -> None:
    """Scenario 03 contains an outer_perimeter frame for TELEMETRY_OFF_PATH."""
    scenario = load_scenario(config.SCENARIOS_DIR / "03_low_battery_altitude.json")
    zones = [f.telemetry.zone for f in scenario.frames]
    assert "outer_perimeter" in zones


def test_parse_hhmm_valid_and_invalid() -> None:
    """parse_hhmm parses valid 24h strings and rejects out-of-range times."""
    assert parse_hhmm("00:01") == 1
    assert parse_hhmm("23:59") == 1439
    with pytest.raises(ScenarioValidationError):
        parse_hhmm("24:00")
    with pytest.raises(ScenarioValidationError):
        parse_hhmm("bad")


def test_loader_rejects_malformed_scenario() -> None:
    """Malformed scenarios (missing fields, bad zone, bad battery, duplicate id) raise ScenarioValidationError."""
    # Missing frames
    bad_empty = _valid_payload()
    bad_empty["frames"] = []
    with pytest.raises(ScenarioValidationError):
        load_scenario_dict(bad_empty)

    # Unknown telemetry zone
    bad_zone = _valid_payload()
    bad_zone["frames"][0]["telemetry"]["zone"] = "mars_base"
    with pytest.raises(ScenarioValidationError):
        load_scenario_dict(bad_zone)

    # Battery > 100
    bad_battery = _valid_payload()
    bad_battery["frames"][0]["telemetry"]["battery_pct"] = 120
    with pytest.raises(ScenarioValidationError):
        load_scenario_dict(bad_battery)

    # Duplicate frame_id
    bad_dup = _valid_payload()
    second = copy.deepcopy(bad_dup["frames"][0])
    bad_dup["frames"].append(second)
    with pytest.raises(ScenarioValidationError):
        load_scenario_dict(bad_dup)

    # Missing title
    bad_title = _valid_payload()
    del bad_title["title"]
    with pytest.raises(ScenarioValidationError):
        load_scenario_dict(bad_title)

"""Unit tests for SQLite + FTS5 index queries in src/index.py."""

from __future__ import annotations

from pathlib import Path

from src import config
from src.analyser import analyse_frame
from src.index import (
    get_alerts,
    get_entity_timeline,
    get_events,
    insert_scenario_data,
    list_objects,
    query_by_object,
    query_by_time,
    query_by_zone,
    search_text,
)
from src.loader import load_scenario
from src.memory import EntityMemory
from src.rules import evaluate_frame, format_entity_name


def _index_scenario(scenario_id: str, db_path: Path) -> None:
    """Run analyser, memory, and rules, then write frames/events/alerts into db_path."""
    scenario = load_scenario(config.SCENARIOS_DIR / f"{scenario_id}.json")
    memory = EntityMemory()
    analysed_frames = []
    events = []
    alerts = []

    for frame in scenario.frames:
        analysed = analyse_frame(frame)
        memory.update(analysed)
        analysed_frames.append(analysed)
        for obj in analysed.objects:
            events.append(
                {
                    "frame_id": analysed.frame_id,
                    "timestamp": analysed.timestamp,
                    "entity": obj.label,
                    "event_type": obj.activity,
                    "zone": obj.zone,
                    "text": f"{format_entity_name(obj)} spotted at {obj.zone.replace('_', ' ')}, {analysed.timestamp}.",
                }
            )
        alerts.extend(evaluate_frame(analysed, memory))

    insert_scenario_data(scenario_id, analysed_frames, events, alerts, db_path=db_path)


def test_query_by_time_range(tmp_path: Path) -> None:
    """query_by_time returns only frames within [start, end] inclusive."""
    db_path = tmp_path / "test.db"
    _index_scenario("01_normal_day", db_path)

    rows = query_by_time("01_normal_day", "10:00", "12:00", db_path=db_path)
    timestamps = [r["timestamp"] for r in rows]
    assert timestamps == ["10:29", "10:30", "10:31", "11:58", "11:59", "12:00"]
    assert rows[-1]["objects"][0]["label"] == "blue_ford_f150"


def test_query_by_object_truck_returns_all_truck_events(tmp_path: Path) -> None:
    """query_by_object('truck') resolves F150 via synonyms and returns both garage visits."""
    db_path = tmp_path / "test.db"
    _index_scenario("01_normal_day", db_path)

    truck_rows = query_by_object("01_normal_day", "truck", db_path=db_path)
    assert [(r["timestamp"], r["label"], r["zone"]) for r in truck_rows] == [
        ("08:15", "blue_ford_f150", "garage"),
        ("12:00", "blue_ford_f150", "garage"),
    ]

    blue_ford_rows = query_by_object("01_normal_day", "blue ford", db_path=db_path)
    assert len(blue_ford_rows) == 2

    person_rows = query_by_object("01_normal_day", "person", db_path=db_path)
    assert len(person_rows) == 2
    assert all(r["label"] == "person_green_vest" for r in person_rows)


def test_query_by_zone_includes_observed_object_zone(tmp_path: Path) -> None:
    """Scenario 05 frames where drone is at perimeter_fence observing server_room are returned for server_room."""
    db_path = tmp_path / "test.db"
    _index_scenario("05_restricted_zone_breach", db_path)

    rows = query_by_zone("05_restricted_zone_breach", "server_room", db_path=db_path)
    assert [r["timestamp"] for r in rows] == ["23:13", "23:14"]


def test_search_text_fts5(tmp_path: Path) -> None:
    """search_text uses FTS5 across descriptions and object labels safely."""
    db_path = tmp_path / "test.db"
    _index_scenario("02_midnight_loiterer", db_path)

    rows = search_text("02_midnight_loiterer", "dark hoodie keypad?", db_path=db_path)
    assert [r["timestamp"] for r in rows] == ["00:03"]

    hoodie_rows = search_text("02_midnight_loiterer", "hoodie", db_path=db_path)
    assert len(hoodie_rows) == 7  # 6 frames with person + 1 departure description


def test_list_objects_alerts_and_timeline(tmp_path: Path) -> None:
    """list_objects, get_alerts(min_severity), get_events, and get_entity_timeline return accurate summaries."""
    db_path = tmp_path / "test.db"
    _index_scenario("05_restricted_zone_breach", db_path)

    objs = list_objects("05_restricted_zone_breach", db_path=db_path)
    assert {o["label"] for o in objs} == {"person_black_jacket", "black_sedan"}

    all_alerts = get_alerts("05_restricted_zone_breach", db_path=db_path)
    crit_alerts = get_alerts("05_restricted_zone_breach", min_severity="critical", db_path=db_path)
    assert len(all_alerts) == 4
    assert len(crit_alerts) == 2
    assert all(a["severity"] == "critical" for a in crit_alerts)

    timeline = get_entity_timeline("05_restricted_zone_breach", "black_sedan", db_path=db_path)
    assert [(t["timestamp"], t["zone"]) for t in timeline] == [
        ("23:18", "fuel_store"),
        ("23:19", "fuel_store"),
    ]
    assert len(get_events("05_restricted_zone_breach", db_path=db_path)) == 4


def test_index_insert_is_idempotent(tmp_path: Path) -> None:
    """Indexing the same scenario twice does not duplicate frames, objects, events, or alerts."""
    db_path = tmp_path / "test.db"
    _index_scenario("02_midnight_loiterer", db_path)
    _index_scenario("02_midnight_loiterer", db_path)

    assert len(query_by_time("02_midnight_loiterer", "00:00", "23:59", db_path=db_path)) == 16
    assert len(get_alerts("02_midnight_loiterer", db_path=db_path)) == 3
    assert len(get_entity_timeline("02_midnight_loiterer", "person_dark_hoodie", db_path=db_path)) == 6

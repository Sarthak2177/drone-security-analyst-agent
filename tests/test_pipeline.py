"""Integration tests for src/pipeline.py."""

from __future__ import annotations

from pathlib import Path

from src import config
from src.index import get_alerts, get_all_frames, get_events, query_by_object
from src.pipeline import run_all_scenarios, run_scenario


def test_truck_logged_correctly(tmp_path: Path) -> None:
    """Scenario 01 logs exact event line 'Blue Ford F150 spotted at garage, 12:00.'."""
    db_path = tmp_path / "pipeline.db"
    res = run_scenario(config.SCENARIOS_DIR / "01_normal_day.json", db_path=db_path)

    event_texts = [ev["text"] for ev in res.events]
    assert "Blue Ford F150 spotted at garage, 08:15." in event_texts
    assert "Blue Ford F150 spotted at garage, 12:00." in event_texts

    db_events = get_events("01_normal_day", db_path=db_path)
    assert any(ev["text"] == "Blue Ford F150 spotted at garage, 12:00." for ev in db_events)


def test_pipeline_idempotent(tmp_path: Path) -> None:
    """Running run_scenario twice on the same DB does not duplicate any rows."""
    db_path = tmp_path / "pipeline.db"
    path = config.SCENARIOS_DIR / "01_normal_day.json"

    res1 = run_scenario(path, db_path=db_path)
    res2 = run_scenario(path, db_path=db_path)

    assert len(res1.frames) == len(res2.frames) == 18
    assert len(get_all_frames("01_normal_day", db_path=db_path)) == 18
    assert len(get_events("01_normal_day", db_path=db_path)) == len(res1.events)
    assert len(get_alerts("01_normal_day", db_path=db_path)) == len(res1.alerts)
    assert len(query_by_object("01_normal_day", "truck", db_path=db_path)) == 2


def test_run_all_scenarios_populates_db(tmp_path: Path) -> None:
    """run_all_scenarios processes all 6 scenarios cleanly into SQLite."""
    db_path = tmp_path / "all.db"
    results = run_all_scenarios(config.SCENARIOS_DIR, db_path=db_path)
    assert len(results) == 6
    assert results["04_delivery_false_positive"].alerts == []
    assert len(results["02_midnight_loiterer"].alerts) == 3
    assert len(results["06_daytime_loiterer_no_vehicle"].alerts) == 1

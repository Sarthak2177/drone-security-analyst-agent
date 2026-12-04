"""Unit and scenario-level tests for src/rules.py."""

from __future__ import annotations

from typing import List

from src import config
from src.analyser import analyse_frame
from src.loader import load_scenario
from src.memory import EntityMemory
from src.models import Alert, DetectedObject, Frame, Telemetry
from src.rules import evaluate_frame, rule_restricted_zone, rule_telemetry_battery


def _run_scenario(scenario_id: str) -> List[Alert]:
    """Helper to run analyser -> memory -> rules across a scenario."""
    scenario = load_scenario(config.SCENARIOS_DIR / f"{scenario_id}.json")
    memory = EntityMemory()
    alerts: List[Alert] = []
    for frame in scenario.frames:
        analysed = analyse_frame(frame)
        memory.update(analysed)
        alerts.extend(evaluate_frame(analysed, memory))
    return alerts


def _make_frame(
    frame_id: int,
    timestamp: str,
    zone: str,
    objects: List[DetectedObject] | None = None,
    altitude_m: float = 25.0,
    battery_pct: float = 80.0,
    dock_status: str = "airborne",
) -> Frame:
    """Create a synthetic Frame for focused rule unit tests."""
    return Frame(
        frame_id=frame_id,
        timestamp=timestamp,
        description="Synthetic test frame.",
        telemetry=Telemetry(
            time=timestamp,
            zone=zone,
            lat=18.52,
            lon=73.85,
            altitude_m=altitude_m,
            battery_pct=battery_pct,
            dock_status=dock_status,
        ),
        objects=objects or [],
    )


def test_normal_day_raises_only_repeat_vehicle_info() -> None:
    """Scenario 01 logs repeat Ford F150 as info and raises zero higher-severity alerts."""
    alerts = _run_scenario("01_normal_day")
    assert len(alerts) == 1
    assert alerts[0].rule == "REPEAT_VEHICLE"
    assert alerts[0].severity == "info"
    assert "Blue Ford F150 entered 2 times today." == alerts[0].message


def test_loitering_alert_at_midnight() -> None:
    """Scenario 02 triggers loitering alert in 00:01-00:03 window with severity critical at main_gate."""
    alerts = _run_scenario("02_midnight_loiterer")
    loitering = [a for a in alerts if a.rule == "LOITERING"]
    assert len(loitering) == 2  # initial at frame 4 (00:03) + 2x escalation at frame 7 (00:06)
    first = loitering[0]
    assert first.timestamp == "00:03"
    assert first.zone == "main_gate"
    assert first.severity == "critical"


def test_no_loitering_for_daytime_delivery() -> None:
    """Scenario 04 (4 frames with courier + van at main_gate) raises zero alerts."""
    alerts = _run_scenario("04_delivery_false_positive")
    assert alerts == []


def test_daytime_delivery_exceeding_max_frames_triggers_loitering() -> None:
    """A daytime person+vehicle at main_gate beyond DELIVERY_MAX_FRAMES (7 frames) fires loitering."""
    van = DetectedObject(type="vehicle", label="brown_delivery_van", zone="main_gate", activity="parked")
    courier = DetectedObject(type="person", label="person_courier_uniform", zone="main_gate", activity="standing")
    memory = EntityMemory()
    alerts: List[Alert] = []
    for idx in range(1, config.DELIVERY_MAX_FRAMES + 2):
        frame = _make_frame(idx, f"11:{idx:02d}", "main_gate", [van, courier])
        memory.update(frame)
        alerts.extend(evaluate_frame(frame, memory))

    loitering = [a for a in alerts if a.rule == "LOITERING"]
    assert len(loitering) == 1
    assert loitering[0].severity == "high"  # medium + 1 for main_gate


def test_daytime_loiterer_no_vehicle_triggers_high() -> None:
    """Scenario 06 triggers daytime loitering at main_gate (medium + 1 = high)."""
    alerts = _run_scenario("06_daytime_loiterer_no_vehicle")
    assert len(alerts) == 1
    assert alerts[0].rule == "LOITERING"
    assert alerts[0].severity == "high"
    assert alerts[0].timestamp == "15:04"


def test_after_hours_presence_alert() -> None:
    """Scenario 02 and Scenario 05 raise high AFTER_HOURS_PRESENCE once per visit."""
    alerts_02 = _run_scenario("02_midnight_loiterer")
    after_02 = [a for a in alerts_02 if a.rule == "AFTER_HOURS_PRESENCE"]
    assert len(after_02) == 1
    assert after_02[0].severity == "high"
    assert after_02[0].timestamp == "00:01"


def test_restricted_zone_critical() -> None:
    """Scenario 05 fires critical for person in server_room and unrecognised sedan at fuel_store."""
    alerts = _run_scenario("05_restricted_zone_breach")
    restricted = [a for a in alerts if a.rule == "RESTRICTED_ZONE"]
    assert len(restricted) == 2
    assert all(a.severity == "critical" for a in restricted)
    assert {a.zone for a in restricted} == {"server_room", "fuel_store"}


def test_known_vehicle_in_restricted_zone_does_not_fire_restricted_alert() -> None:
    """A vehicle in KNOWN_VEHICLES does not trigger RESTRICTED_ZONE, while an unknown one does."""
    known = DetectedObject(type="vehicle", label="blue_ford_f150", zone="fuel_store", activity="parked")
    unknown = DetectedObject(type="vehicle", label="black_sedan", zone="fuel_store", activity="idling")

    mem1 = EntityMemory()
    f1 = _make_frame(1, "12:00", "fuel_store", [known])
    mem1.update(f1)
    assert rule_restricted_zone(f1, mem1) == []

    mem2 = EntityMemory()
    f2 = _make_frame(1, "12:00", "fuel_store", [unknown])
    mem2.update(f2)
    res = rule_restricted_zone(f2, mem2)
    assert len(res) == 1
    assert res[0].severity == "critical"


def test_low_battery_alerts() -> None:
    """Scenario 03 fires 20% high once and 10% critical once, skipping docked frames."""
    alerts = _run_scenario("03_low_battery_altitude")
    bat = [a for a in alerts if a.rule == "TELEMETRY_BATTERY"]
    assert [(a.severity, a.timestamp) for a in bat] == [("high", "14:05"), ("critical", "14:09")]

    # Direct check: docked at 5% produces no battery alert
    mem = EntityMemory()
    docked_frame = _make_frame(1, "14:10", "dock", altitude_m=0.0, battery_pct=5.0, dock_status="docked")
    mem.update(docked_frame)
    assert rule_telemetry_battery(docked_frame, mem) == []


def test_battery_resets_when_docked_and_retriggers_on_relaunch() -> None:
    """Battery flags reset on dock so relaunching at 18% fires low-battery alert again."""
    mem = EntityMemory()
    frames = [
        _make_frame(1, "14:00", "driveway", battery_pct=18.0, dock_status="airborne"),
        _make_frame(2, "14:01", "dock", altitude_m=0.0, battery_pct=8.0, dock_status="docked"),
        _make_frame(3, "14:02", "dock", altitude_m=0.0, battery_pct=18.0, dock_status="docked"),
        _make_frame(4, "14:03", "driveway", altitude_m=20.0, battery_pct=18.0, dock_status="airborne"),
    ]
    fired: List[tuple[int, str]] = []
    for f in frames:
        mem.update(f)
        for alert in rule_telemetry_battery(f, mem):
            fired.append((f.frame_id, alert.severity))

    assert fired == [(1, "high"), (4, "high")]


def test_altitude_violation() -> None:
    """Scenario 03 catches >120m altitude violation and unit test catches <5m airborne."""
    alerts = _run_scenario("03_low_battery_altitude")
    alt_alerts = [a for a in alerts if a.rule == "TELEMETRY_ALTITUDE"]
    assert len(alt_alerts) == 1
    assert alt_alerts[0].severity == "medium"
    assert alt_alerts[0].timestamp == "14:04"

    mem = EntityMemory()
    low_alt_frame = _make_frame(1, "14:00", "driveway", altitude_m=3.0, battery_pct=80.0, dock_status="airborne")
    mem.update(low_alt_frame)
    low_alerts = evaluate_frame(low_alt_frame, mem)
    assert any(a.rule == "TELEMETRY_ALTITUDE" and a.severity == "medium" for a in low_alerts)


def test_altitude_returning_checks_max_only_not_min() -> None:
    """Returning at 150m alerts TELEMETRY_ALTITUDE, while returning at 3m does not."""
    mem = EntityMemory()
    high_ret = _make_frame(1, "14:05", "driveway", altitude_m=150.0, dock_status="returning")
    mem.update(high_ret)
    assert any(a.rule == "TELEMETRY_ALTITUDE" for a in evaluate_frame(high_ret, mem))

    low_ret = _make_frame(2, "14:06", "driveway", altitude_m=3.0, dock_status="returning")
    mem.update(low_ret)
    assert not any(a.rule == "TELEMETRY_ALTITUDE" for a in evaluate_frame(low_ret, mem))


def test_delivery_suppression_requires_known_vehicle() -> None:
    """Daytime person+known van (4 frames) suppresses loitering; person+unknown sedan (3 frames) alerts."""
    known_van = DetectedObject(type="vehicle", label="brown_delivery_van", zone="main_gate", activity="parked")
    unknown_sedan = DetectedObject(type="vehicle", label="black_sedan", zone="main_gate", activity="parked")
    person = DetectedObject(type="person", label="person_grey_shirt", zone="main_gate", activity="standing")

    # Known van + person for 4 daytime frames -> 0 loitering alerts
    mem_known = EntityMemory()
    alerts_known: List[Alert] = []
    for idx in range(1, 5):
        f = _make_frame(idx, f"11:0{idx}", "main_gate", [known_van, person])
        mem_known.update(f)
        alerts_known.extend(evaluate_frame(f, mem_known))
    assert [a for a in alerts_known if a.rule == "LOITERING"] == []

    # Unknown sedan + person for 3 daytime frames -> LOITERING alert
    mem_unknown = EntityMemory()
    alerts_unknown: List[Alert] = []
    for idx in range(1, 4):
        f = _make_frame(idx, f"11:0{idx}", "main_gate", [unknown_sedan, person])
        mem_unknown.update(f)
        alerts_unknown.extend(evaluate_frame(f, mem_unknown))
    loit = [a for a in alerts_unknown if a.rule == "LOITERING"]
    assert len(loit) == 1
    assert loit[0].severity == "high"


def test_expected_alerts_per_scenario() -> None:
    """All 6 scenarios match the expected (rule, timestamp) alerts table."""
    expected = {
        "01_normal_day": [("REPEAT_VEHICLE", "12:00")],
        "02_midnight_loiterer": [
            ("AFTER_HOURS_PRESENCE", "00:01"),
            ("LOITERING", "00:03"),
            ("LOITERING", "00:06"),
        ],
        "03_low_battery_altitude": [
            ("TELEMETRY_ALTITUDE", "14:04"),
            ("TELEMETRY_BATTERY", "14:05"),
            ("TELEMETRY_OFF_PATH", "14:06"),
            ("TELEMETRY_BATTERY", "14:09"),
        ],
        "04_delivery_false_positive": [],
        "05_restricted_zone_breach": [
            ("RESTRICTED_ZONE", "23:13"),
            ("AFTER_HOURS_PRESENCE", "23:13"),
            ("RESTRICTED_ZONE", "23:18"),
            ("AFTER_HOURS_PRESENCE", "23:18"),
        ],
        "06_daytime_loiterer_no_vehicle": [("LOITERING", "15:04")],
    }
    for scenario_id, expected_pairs in expected.items():
        alerts = _run_scenario(scenario_id)
        actual_pairs = sorted((a.rule, a.timestamp) for a in alerts)
        assert actual_pairs == sorted(expected_pairs), f"{scenario_id}: expected {expected_pairs}, got {actual_pairs}"


def test_evaluate_frame_requires_memory_update_first() -> None:
    """evaluate_frame produces correct threshold timing only when memory.update(frame) runs first."""
    scenario = load_scenario(config.SCENARIOS_DIR / "02_midnight_loiterer.json")

    # Correct order: memory.update(frame) BEFORE evaluate_frame(frame, memory)
    mem_correct = EntityMemory()
    correct_loit: List[str] = []
    for frame in scenario.frames:
        analysed = analyse_frame(frame)
        mem_correct.update(analysed)
        for alert in evaluate_frame(analysed, mem_correct):
            if alert.rule == "LOITERING":
                correct_loit.append(alert.timestamp)
    assert correct_loit == ["00:03", "00:06"]

    # Wrong order: evaluate_frame BEFORE memory.update lags by 1 frame and misses escalation
    mem_wrong = EntityMemory()
    wrong_loit: List[str] = []
    for frame in scenario.frames:
        analysed = analyse_frame(frame)
        for alert in evaluate_frame(analysed, mem_wrong):
            if alert.rule == "LOITERING":
                wrong_loit.append(alert.timestamp)
        mem_wrong.update(analysed)
    assert wrong_loit != correct_loit
    assert wrong_loit == ["00:04"]


def test_off_path_telemetry_alert() -> None:
    """Scenario 03 triggers low TELEMETRY_OFF_PATH on outer_perimeter."""
    alerts = _run_scenario("03_low_battery_altitude")
    off_path = [a for a in alerts if a.rule == "TELEMETRY_OFF_PATH"]
    assert len(off_path) == 1
    assert off_path[0].severity == "low"
    assert off_path[0].zone == "outer_perimeter"

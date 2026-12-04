"""Unit tests for src/analyser.py and src/memory.py."""

from __future__ import annotations

from dataclasses import replace

from src import config
from src.analyser import analyse_frame, analyse_frames, parse_description
from src.loader import load_all_scenarios, load_scenario
from src.memory import EntityMemory
from src.models import DetectedObject, Frame, Telemetry


def _make_frame(frame_id: int, timestamp: str, zone: str, objects: list[DetectedObject], desc: str = "patrol") -> Frame:
    """Create a synthetic Frame helper for memory unit tests."""
    return Frame(
        frame_id=frame_id,
        timestamp=timestamp,
        description=desc,
        telemetry=Telemetry(
            time=timestamp,
            zone=zone,
            lat=18.52,
            lon=73.85,
            altitude_m=25.0,
            battery_pct=85.0,
            dock_status="airborne",
        ),
        objects=objects,
    )


def test_repeat_vehicle_detected() -> None:
    """Scenario 01 counts exactly 2 visits for blue_ford_f150, not 1 and not 3."""
    scenario = load_scenario(config.SCENARIOS_DIR / "01_normal_day.json")
    memory = EntityMemory()
    for frame in scenario.frames:
        analysed = analyse_frame(frame)
        memory.update(analysed)

    assert memory.get_visit_count("blue_ford_f150") == 2
    assert memory.get_dwell("blue_ford_f150", "garage") == 2
    assert memory.get_visit_count("white_sprinter_van") == 1
    assert memory.get_visit_count("person_green_vest") == 1
    assert memory.get_dwell("person_green_vest", "backyard") == 2


def test_consecutive_frames_break_on_time_gap_over_two_minutes() -> None:
    """Adjacent frames > 2 minutes apart reset consecutive streak and count a new visit."""
    truck = DetectedObject(
        type="vehicle",
        label="blue_ford_f150",
        zone="garage",
        activity="parking",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
    )
    memory = EntityMemory()
    memory.update(_make_frame(1, "08:15", "garage", [truck]))
    memory.update(_make_frame(2, "08:20", "garage", [truck]))  # 5-min gap (> 2 min)

    track = memory.get_entity("blue_ford_f150")
    assert track is not None
    assert track.consecutive_frames_in_current_zone == 1
    assert track.visits == 2


def test_zone_transition_starts_new_visit_and_resets_consecutive_dwell() -> None:
    """Moving to a new zone starts a new visit and resets consecutive dwell in current zone."""
    person = DetectedObject(type="person", label="person_dark_hoodie", zone="main_gate", activity="standing")
    person_moved = DetectedObject(type="person", label="person_dark_hoodie", zone="driveway", activity="walking")

    memory = EntityMemory()
    memory.update(_make_frame(1, "00:01", "main_gate", [person]))
    memory.update(_make_frame(2, "00:02", "main_gate", [person]))
    assert memory.get_entity("person_dark_hoodie").consecutive_frames_in_current_zone == 2

    memory.update(_make_frame(3, "00:03", "driveway", [person_moved]))
    track = memory.get_entity("person_dark_hoodie")
    assert track.visits == 2
    assert track.current_zone == "driveway"
    assert track.consecutive_frames_in_current_zone == 1
    assert memory.get_dwell("person_dark_hoodie") == 3
    assert memory.get_dwell("person_dark_hoodie", "main_gate") == 2


def test_absent_frame_resets_consecutive_dwell() -> None:
    """An empty frame breaks the consecutive streak and starts a new visit upon return."""
    person = DetectedObject(type="person", label="person_dark_hoodie", zone="main_gate", activity="standing")
    memory = EntityMemory()
    memory.update(_make_frame(1, "00:01", "main_gate", [person]))
    memory.update(_make_frame(2, "00:02", "main_gate", [person]))
    memory.update(_make_frame(3, "00:03", "main_gate", []))
    assert memory.get_entity("person_dark_hoodie").consecutive_frames_in_current_zone == 0

    memory.update(_make_frame(4, "00:04", "main_gate", [person]))
    track = memory.get_entity("person_dark_hoodie")
    assert track.consecutive_frames_in_current_zone == 1
    assert track.visits == 2


def test_analyser_parses_text_when_objects_missing() -> None:
    """analyser.py extracts vehicles/persons from free-text descriptions when objects=[] and ignores negatives."""
    empty = parse_description("Driveway empty; no vehicles or persons observed.", "driveway")
    assert empty == []

    truck_objs = parse_description("Blue Ford F150 pulling into the garage.", "driveway")
    assert len(truck_objs) == 1
    assert truck_objs[0].type == "vehicle"
    assert truck_objs[0].label == "blue_ford_f150"
    assert truck_objs[0].zone == "garage"

    frame = _make_frame(1, "00:01", "main_gate", [], desc="Person in dark hoodie still loitering near main gate.")
    analysed = analyse_frame(frame)
    assert len(analysed.objects) == 1
    assert analysed.objects[0].type == "person"
    assert analysed.objects[0].label == "person_dark_hoodie"
    assert analysed.objects[0].activity == "present"


def test_memory_summary_structure() -> None:
    """summary() returns counts, per-entity details, and human-readable highlights."""
    scenario = load_scenario(config.SCENARIOS_DIR / "02_midnight_loiterer.json")
    memory = EntityMemory()
    for frame in scenario.frames:
        memory.update(analyse_frame(frame))

    summary = memory.summary()
    assert summary["total_entities"] == 1
    assert summary["entities"][0]["label"] == "person_dark_hoodie"
    assert summary["entities"][0]["total_dwell_by_zone"]["main_gate"] == 6
    assert len(summary["highlights"]) == 1


def test_round_trip_blanked_objects_across_all_scenarios() -> None:
    """Blanking objects and running analyse_frames matches ground-truth (type, zone) and keeps one person label."""
    scenarios = load_all_scenarios(config.SCENARIOS_DIR)
    mismatches: list[str] = []

    for scenario_id, scenario in scenarios.items():
        blanked = [replace(f, objects=[]) for f in scenario.frames]
        analysed = analyse_frames(blanked)

        prev_person_labels: list[str] = []
        for orig, parsed in zip(scenario.frames, analysed):
            orig_pairs = sorted((o.type, o.zone) for o in orig.objects)
            parsed_pairs = sorted((o.type, o.zone) for o in parsed.objects)
            if orig_pairs != parsed_pairs:
                mismatches.append(
                    f"{scenario_id} frame {orig.frame_id} ({orig.timestamp}): "
                    f"expected={orig_pairs}, got={parsed_pairs} | desc={orig.description!r}"
                )

            curr_persons = [o.label for o in parsed.objects if o.type == "person"]
            if curr_persons and prev_person_labels:
                if curr_persons[0] != prev_person_labels[0]:
                    mismatches.append(
                        f"{scenario_id} frame {orig.frame_id}: person label drifted "
                        f"from {prev_person_labels[0]!r} to {curr_persons[0]!r}"
                    )
            prev_person_labels = curr_persons

    if mismatches:
        print("\nRound-trip mismatches:\n" + "\n".join(mismatches))
    assert not mismatches


def test_scenario_02_blanked_integration_reaches_six_consecutive_frames() -> None:
    """Scenario 02 with objects blanked, parsed, and fed to EntityMemory reaches consecutive_frames==6."""
    scenario = load_scenario(config.SCENARIOS_DIR / "02_midnight_loiterer.json")
    blanked = [replace(f, objects=[]) for f in scenario.frames]
    analysed = analyse_frames(blanked)

    memory = EntityMemory()
    max_consecutive = 0
    for frame in analysed:
        memory.update(frame)
        track = memory.get_entity("person_dark_hoodie")
        if track is not None:
            max_consecutive = max(max_consecutive, track.consecutive_frames_in_current_zone)

    assert max_consecutive == 6


def test_memory_update_must_receive_empty_frames_for_adjacency() -> None:
    """Passing empty frames to memory.update() breaks adjacency; skipping them breaks visit tracking."""
    person = DetectedObject(type="person", label="person_red_cap", zone="main_gate", activity="standing")
    f1 = _make_frame(1, "15:00", "main_gate", [person])
    f2_empty = _make_frame(2, "15:01", "main_gate", [])
    f3 = _make_frame(3, "15:02", "main_gate", [person])

    # Correct: every frame (including empty frame) passed to update()
    mem_full = EntityMemory()
    for frame in (f1, f2_empty, f3):
        mem_full.update(frame)
    track_full = mem_full.get_entity("person_red_cap")
    assert track_full is not None
    assert track_full.consecutive_frames_in_current_zone == 1
    assert track_full.visits == 2

    # Demonstration: skipping the empty frame collapses adjacency into a single visit
    mem_skipped = EntityMemory()
    for frame in (f1, f3):
        mem_skipped.update(frame)
    track_skipped = mem_skipped.get_entity("person_red_cap")
    assert track_skipped is not None
    assert track_skipped.consecutive_frames_in_current_zone == 2
    assert track_skipped.visits == 1

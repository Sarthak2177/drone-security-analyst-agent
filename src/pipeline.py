"""End-to-end patrol pipeline: load -> analyse -> memory -> rules -> SQLite index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

from src import config
from src.analyser import analyse_frame
from src.index import insert_scenario_data
from src.loader import load_all_scenarios, load_scenario
from src.memory import EntityMemory
from src.models import Alert, DetectedObject, Frame, Scenario
from src.rules import evaluate_frame, format_entity_name


@dataclass
class PipelineResult:
    """Outputs produced by running one scenario through the full pipeline."""

    scenario: Scenario
    frames: List[Frame]
    memory: EntityMemory
    events: List[Dict[str, Any]]
    alerts: List[Alert]
    min_battery_pct: float
    total_objects: int


def format_event_line(frame: Frame, obj: DetectedObject) -> str:
    """Format a single human-readable event log line for a detected object."""
    zone_label = obj.zone.replace("_", " ")
    return f"{format_entity_name(obj)} spotted at {zone_label}, {frame.timestamp}."


def run_scenario(
    scenario_or_path: Union[Scenario, Path, str],
    db_path: Path = config.DB_PATH,
    use_llm: bool = False,
) -> PipelineResult:
    """Execute the full pipeline for a single scenario.

    Order per frame is strictly:
      1. analyse_frame(frame)
      2. memory.update(analysed)   # MUST run before rules so dwell/visits reflect current frame
      3. evaluate_frame(analysed, memory)
    After all frames are processed, results are idempotently written to SQLite via insert_scenario_data.
    """
    scenario = (
        scenario_or_path
        if isinstance(scenario_or_path, Scenario)
        else load_scenario(scenario_or_path)
    )

    memory = EntityMemory()
    analysed_frames: List[Frame] = []
    events: List[Dict[str, Any]] = []
    alerts: List[Alert] = []
    total_objects = 0

    for frame in scenario.frames:
        analysed = analyse_frame(frame, use_llm=use_llm)
        memory.update(analysed)
        analysed_frames.append(analysed)

        for obj in analysed.objects:
            total_objects += 1
            events.append(
                {
                    "frame_id": analysed.frame_id,
                    "timestamp": analysed.timestamp,
                    "entity": obj.label,
                    "event_type": obj.activity,
                    "zone": obj.zone,
                    "text": format_event_line(analysed, obj),
                }
            )

        alerts.extend(evaluate_frame(analysed, memory))

    insert_scenario_data(
        scenario_id=scenario.scenario_id,
        frames=analysed_frames,
        events=events,
        alerts=alerts,
        db_path=db_path,
    )

    min_battery = min(f.telemetry.battery_pct for f in analysed_frames)
    return PipelineResult(
        scenario=scenario,
        frames=analysed_frames,
        memory=memory,
        events=events,
        alerts=alerts,
        min_battery_pct=min_battery,
        total_objects=total_objects,
    )


def run_all_scenarios(
    scenarios_dir: Path = config.SCENARIOS_DIR,
    db_path: Path = config.DB_PATH,
    use_llm: bool = False,
) -> Dict[str, PipelineResult]:
    """Load and run every scenario in scenarios_dir, indexing all into db_path."""
    scenarios = load_all_scenarios(scenarios_dir)
    return {
        sid: run_scenario(scenario, db_path=db_path, use_llm=use_llm)
        for sid, scenario in scenarios.items()
    }


def _main() -> None:
    """CLI entrypoint to run all scenarios and print logs + alerts."""
    results = run_all_scenarios()
    for sid, res in results.items():
        print(f"\n=== {sid}: {res.scenario.title} ({len(res.frames)} frames) ===")
        print(f"Entities tracked: {res.memory.summary()['total_entities']} | Min battery: {res.min_battery_pct:.0f}%")
        print("Events:")
        for ev in res.events:
            print(f"  [{ev['timestamp']}] {ev['text']}")
        if not res.events:
            print("  (none)")
        print("Alerts:")
        for al in res.alerts:
            print(f"  [{al.severity.upper()}] ({al.rule} @ {al.timestamp}) {al.message}")
        if not res.alerts:
            print("  (none)")


if __name__ == "__main__":
    _main()

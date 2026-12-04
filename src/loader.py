"""Scenario JSON loader and strict schema validator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Union

from src import config
from src.models import DetectedObject, Frame, Scenario, Telemetry

_HHMM_RE = re.compile(r"^(\d{2}):(\d{2})$")


class ScenarioValidationError(ValueError):
    """Raised when a scenario JSON payload fails schema or value validation."""


def parse_hhmm(value: Any) -> int:
    """Parse an HH:MM 24-hour timestamp into minutes since midnight."""
    if not isinstance(value, str):
        raise ScenarioValidationError(f"Timestamp must be a string HH:MM, got {type(value).__name__}.")
    match = _HHMM_RE.match(value.strip())
    if not match:
        raise ScenarioValidationError(f"Invalid timestamp format '{value}'; expected HH:MM.")
    hours, minutes = int(match.group(1)), int(match.group(2))
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        raise ScenarioValidationError(f"Timestamp out of range: '{value}'.")
    return hours * 60 + minutes


def _require_non_empty_str(data: Dict[str, Any], key: str, context: str) -> str:
    """Extract a required non-empty string field."""
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ScenarioValidationError(f"{context}: '{key}' must be a non-empty string.")
    return val.strip()


def _require_number(data: Dict[str, Any], key: str, context: str) -> float:
    """Extract a required int/float field (excluding booleans)."""
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ScenarioValidationError(f"{context}: '{key}' must be a number.")
    return float(val)


def _parse_telemetry(raw: Any, frame_id: int) -> Telemetry:
    """Validate and construct a Telemetry object for a frame."""
    ctx = f"frame {frame_id} telemetry"
    if not isinstance(raw, dict):
        raise ScenarioValidationError(f"{ctx}: must be an object.")

    time_str = _require_non_empty_str(raw, "time", ctx)
    parse_hhmm(time_str)

    zone = _require_non_empty_str(raw, "zone", ctx)
    if zone not in config.VALID_ZONES:
        raise ScenarioValidationError(f"{ctx}: unknown zone '{zone}'.")

    lat = _require_number(raw, "lat", ctx)
    lon = _require_number(raw, "lon", ctx)
    altitude_m = _require_number(raw, "altitude_m", ctx)
    if altitude_m < 0:
        raise ScenarioValidationError(f"{ctx}: 'altitude_m' cannot be negative.")

    battery_pct = _require_number(raw, "battery_pct", ctx)
    if not (0.0 <= battery_pct <= 100.0):
        raise ScenarioValidationError(f"{ctx}: 'battery_pct' must be between 0 and 100.")

    dock_status = _require_non_empty_str(raw, "dock_status", ctx)

    return Telemetry(
        time=time_str,
        zone=zone,
        lat=lat,
        lon=lon,
        altitude_m=altitude_m,
        battery_pct=battery_pct,
        dock_status=dock_status,
    )


def _parse_object(raw: Any, frame_id: int, idx: int) -> DetectedObject:
    """Validate and construct a DetectedObject from frame metadata."""
    ctx = f"frame {frame_id} object[{idx}]"
    if not isinstance(raw, dict):
        raise ScenarioValidationError(f"{ctx}: must be an object.")

    obj_type = _require_non_empty_str(raw, "type", ctx)
    label = _require_non_empty_str(raw, "label", ctx)
    zone = _require_non_empty_str(raw, "zone", ctx)
    if zone not in config.VALID_ZONES:
        raise ScenarioValidationError(f"{ctx}: unknown zone '{zone}'.")

    activity = raw.get("activity", "present")
    if not isinstance(activity, str) or not activity.strip():
        raise ScenarioValidationError(f"{ctx}: 'activity' must be a non-empty string.")

    raw_attrs = raw.get("attributes", {})
    if not isinstance(raw_attrs, dict):
        raise ScenarioValidationError(f"{ctx}: 'attributes' must be an object.")
    attributes = {str(k): str(v) for k, v in raw_attrs.items()}

    return DetectedObject(
        type=obj_type,
        label=label,
        zone=zone,
        activity=activity.strip(),
        attributes=attributes,
    )


def _parse_frame(raw: Any, seen_ids: set[int]) -> Frame:
    """Validate and construct a Frame dataclass."""
    if not isinstance(raw, dict):
        raise ScenarioValidationError("Each frame entry must be an object.")

    frame_id = raw.get("frame_id")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id <= 0:
        raise ScenarioValidationError(f"Invalid frame_id '{frame_id}'; must be a positive integer.")
    if frame_id in seen_ids:
        raise ScenarioValidationError(f"Duplicate frame_id {frame_id}.")
    seen_ids.add(frame_id)

    ctx = f"frame {frame_id}"
    timestamp = _require_non_empty_str(raw, "timestamp", ctx)
    parse_hhmm(timestamp)
    description = _require_non_empty_str(raw, "description", ctx)
    telemetry = _parse_telemetry(raw.get("telemetry"), frame_id)

    raw_objects = raw.get("objects", [])
    if not isinstance(raw_objects, list):
        raise ScenarioValidationError(f"{ctx}: 'objects' must be a list.")
    objects = [_parse_object(obj, frame_id, i) for i, obj in enumerate(raw_objects)]

    return Frame(
        frame_id=frame_id,
        timestamp=timestamp,
        description=description,
        telemetry=telemetry,
        objects=objects,
    )


def load_scenario_dict(data: Any) -> Scenario:
    """Validate an in-memory scenario dict and return a Scenario instance."""
    if not isinstance(data, dict):
        raise ScenarioValidationError("Scenario root must be a JSON object.")

    scenario_id = _require_non_empty_str(data, "scenario_id", "scenario")
    title = _require_non_empty_str(data, "title", "scenario")
    property_name = _require_non_empty_str(data, "property", "scenario")
    date = _require_non_empty_str(data, "date", "scenario")

    raw_frames = data.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ScenarioValidationError("scenario: 'frames' must be a non-empty list.")

    seen_ids: set[int] = set()
    frames = [_parse_frame(item, seen_ids) for item in raw_frames]

    return Scenario(
        scenario_id=scenario_id,
        title=title,
        property_name=property_name,
        date=date,
        frames=frames,
    )


def load_scenario(path: Union[Path, str]) -> Scenario:
    """Load and validate a scenario JSON file from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Scenario file not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScenarioValidationError(f"Invalid JSON in {file_path.name}: {exc}") from exc
    return load_scenario_dict(data)


def list_scenarios(scenarios_dir: Path = config.SCENARIOS_DIR) -> List[Path]:
    """Return sorted scenario JSON paths in the scenarios directory."""
    if not scenarios_dir.exists():
        return []
    return sorted(scenarios_dir.glob("*.json"))


def load_all_scenarios(scenarios_dir: Path = config.SCENARIOS_DIR) -> Dict[str, Scenario]:
    """Load and validate every scenario JSON file keyed by scenario_id."""
    scenarios: Dict[str, Scenario] = {}
    for path in list_scenarios(scenarios_dir):
        scenario = load_scenario(path)
        scenarios[scenario.scenario_id] = scenario
    return scenarios

"""Rule-based security and telemetry alert engine."""

from __future__ import annotations

from typing import Callable, List

from src import config
from src.loader import parse_hhmm
from src.memory import EntityMemory
from src.models import Alert, DetectedObject, Frame


def is_after_hours(timestamp: str) -> bool:
    """Return True when timestamp falls inside configured night hours."""
    hour = parse_hhmm(timestamp) // 60
    return hour >= config.AFTER_HOURS_START or hour < config.AFTER_HOURS_END


def _escalate_severity(base: str, steps: int = 1) -> str:
    """Increase severity by `steps` levels, clamped at 'critical'."""
    idx = config.SEVERITY_LEVELS.index(base)
    target = min(len(config.SEVERITY_LEVELS) - 1, idx + steps)
    return config.SEVERITY_LEVELS[target]


def format_entity_name(obj: DetectedObject) -> str:
    """Format a DetectedObject into a human-readable display string."""
    if obj.type == "vehicle":
        color = obj.attributes.get("color", "").strip()
        make = obj.attributes.get("make", "").strip()
        model = obj.attributes.get("model", "").strip()
        parts = [p for p in (color, make, model) if p and p.lower() != "unknown"]
        if parts:
            return " ".join(p.capitalize() if i == 0 else p for i, p in enumerate(parts))
    return obj.label.replace("_", " ").capitalize()


def _make_alert(
    frame: Frame,
    rule: str,
    severity: str,
    zone: str,
    entity: str,
    message: str,
    recommended_action: str,
) -> Alert:
    """Construct a deterministic Alert dataclass instance."""
    alert_id = f"{rule.lower()}_f{frame.frame_id}_{entity}"
    return Alert(
        alert_id=alert_id,
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        rule=rule,
        severity=severity,
        zone=zone,
        entity=entity,
        message=message,
        recommended_action=recommended_action,
    )


def rule_loitering(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Alert when a person stays in the same zone >= LOITER_MIN_FRAMES consecutive frames."""
    alerts: List[Alert] = []
    after_hours = is_after_hours(frame.timestamp)

    for obj in frame.objects:
        if obj.type != "person":
            continue
        track = memory.get_entity(obj.label)
        consecutive = track.consecutive_frames_in_current_zone if track else 1

        has_known_vehicle_same_zone = any(
            other.type == "vehicle"
            and other.zone == obj.zone
            and other.label in config.KNOWN_VEHICLES
            for other in frame.objects
        )
        is_day_delivery = (not after_hours) and has_known_vehicle_same_zone

        if is_day_delivery:
            if consecutive != config.DELIVERY_MAX_FRAMES + 1:
                continue
        elif consecutive not in (config.LOITER_MIN_FRAMES, config.LOITER_ESCALATE_FRAMES):
            continue

        base = "high" if after_hours else "medium"
        severity = _escalate_severity(base, 1) if obj.zone in config.HIGH_PRIORITY_ZONES else base
        zone_label = obj.zone.replace("_", " ")

        if consecutive >= config.LOITER_ESCALATE_FRAMES:
            msg = (
                f"Extended loitering: {format_entity_name(obj)} at {zone_label} "
                f"for {consecutive} frames, {frame.timestamp}."
            )
            action = "Sound drone deterrent siren, lock perimeter gates, and notify property owner immediately."
        else:
            msg = f"Person loitering at {zone_label}, {frame.timestamp}."
            action = "Keep drone hovering on subject, activate spotlight, and monitor for entry attempt."

        alerts.append(
            _make_alert(
                frame=frame,
                rule="LOITERING",
                severity=severity,
                zone=obj.zone,
                entity=obj.label,
                message=msg,
                recommended_action=action,
            )
        )
    return alerts


def rule_after_hours_presence(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Alert when any person or vehicle is detected outside dock during configured after-hours."""
    if not is_after_hours(frame.timestamp):
        return []

    alerts: List[Alert] = []
    for obj in frame.objects:
        if obj.type not in ("person", "vehicle") or obj.zone == "dock":
            continue
        track = memory.get_entity(obj.label)
        if track is not None and track.consecutive_frames_in_current_zone != 1:
            continue

        zone_label = obj.zone.replace("_", " ")
        alerts.append(
            _make_alert(
                frame=frame,
                rule="AFTER_HOURS_PRESENCE",
                severity="high",
                zone=obj.zone,
                entity=obj.label,
                message=f"After-hours {obj.type} detected: {format_entity_name(obj)} at {zone_label}, {frame.timestamp}.",
                recommended_action="Track subject visually and verify authorization with property owner.",
            )
        )
    return alerts


def rule_repeat_vehicle(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Log info at REPEAT_VISITS_INFO and medium alert at >= REPEAT_VISITS_ALERT."""
    alerts: List[Alert] = []
    for obj in frame.objects:
        if obj.type != "vehicle":
            continue
        track = memory.get_entity(obj.label)
        if track is None or track.consecutive_frames_in_current_zone != 1:
            continue

        if track.visits >= config.REPEAT_VISITS_ALERT:
            severity = "medium"
            action = "Verify driver identity against recurring visitor whitelist."
        elif track.visits >= config.REPEAT_VISITS_INFO:
            severity = "info"
            action = "Log recurring property arrival for daily activity summary."
        else:
            continue

        name = format_entity_name(obj)
        alerts.append(
            _make_alert(
                frame=frame,
                rule="REPEAT_VEHICLE",
                severity=severity,
                zone=obj.zone,
                entity=obj.label,
                message=f"{name} entered {track.visits} times today.",
                recommended_action=action,
            )
        )
    return alerts


def rule_restricted_zone(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Fire critical alert for any person or unrecognised vehicle inside a restricted zone."""
    alerts: List[Alert] = []
    for obj in frame.objects:
        if obj.zone not in config.RESTRICTED_ZONES:
            continue

        is_person = obj.type == "person"
        is_unrecognised_vehicle = obj.type == "vehicle" and obj.label not in config.KNOWN_VEHICLES
        if not (is_person or is_unrecognised_vehicle):
            continue

        track = memory.get_entity(obj.label)
        if track is not None and track.consecutive_frames_in_current_zone != 1:
            continue

        zone_label = obj.zone.replace("_", " ")
        alerts.append(
            _make_alert(
                frame=frame,
                rule="RESTRICTED_ZONE",
                severity="critical",
                zone=obj.zone,
                entity=obj.label,
                message=f"Restricted zone breach: {format_entity_name(obj)} at {zone_label}, {frame.timestamp}.",
                recommended_action="Trigger security alarm, dispatch on-site response, and record high-res close-up.",
            )
        )
    return alerts


def rule_telemetry_battery(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Alert once per threshold crossing below BATTERY_LOW_PCT or BATTERY_CRITICAL_PCT; reset when docked."""
    if frame.telemetry.dock_status == "docked":
        memory.rule_flags.discard("battery_low")
        memory.rule_flags.discard("battery_critical")
        return []

    battery = frame.telemetry.battery_pct
    if battery >= config.BATTERY_LOW_PCT:
        memory.rule_flags.discard("battery_low")
        memory.rule_flags.discard("battery_critical")
        return []

    if battery < config.BATTERY_CRITICAL_PCT:
        if "battery_critical" in memory.rule_flags:
            return []
        memory.rule_flags.add("battery_critical")
        memory.rule_flags.add("battery_low")
        return [
            _make_alert(
                frame=frame,
                rule="TELEMETRY_BATTERY",
                severity="critical",
                zone=frame.telemetry.zone,
                entity="drone",
                message=(
                    f"Battery critical ({battery:.0f}% < {config.BATTERY_CRITICAL_PCT:.0f}%): "
                    f"immediate return to dock, {frame.timestamp}."
                ),
                recommended_action="Abort patrol immediately and execute emergency auto-landing at dock.",
            )
        ]

    if "battery_low" in memory.rule_flags:
        return []
    memory.rule_flags.add("battery_low")
    return [
        _make_alert(
            frame=frame,
            rule="TELEMETRY_BATTERY",
            severity="high",
            zone=frame.telemetry.zone,
            entity="drone",
            message=(
                f"Low battery ({battery:.0f}% < {config.BATTERY_LOW_PCT:.0f}%): "
                f"return to dock, {frame.timestamp}."
            ),
            recommended_action="Abort patrol and return to dock for recharging.",
        )
    ]


def rule_telemetry_altitude(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Alert when altitude > MAX_ALT_M (airborne/returning) or < MIN_ALT_M (airborne only)."""
    _ = memory
    status = frame.telemetry.dock_status
    alt = frame.telemetry.altitude_m

    exceeds_max = status in ("airborne", "returning") and alt > config.MAX_ALT_M
    below_min = status == "airborne" and alt < config.MIN_ALT_M
    if not (exceeds_max or below_min):
        return []

    bound = f">{config.MAX_ALT_M:.0f}m" if exceeds_max else f"<{config.MIN_ALT_M:.0f}m"
    return [
        _make_alert(
            frame=frame,
            rule="TELEMETRY_ALTITUDE",
            severity="medium",
            zone=frame.telemetry.zone,
            entity="drone",
            message=(
                f"Altitude out of bounds ({alt:.1f}m, {bound}) at "
                f"{frame.telemetry.zone.replace('_', ' ')}, {frame.timestamp}."
            ),
            recommended_action=(
                f"Stabilize flight altitude within safe patrol envelope "
                f"({config.MIN_ALT_M:.0f}m-{config.MAX_ALT_M:.0f}m)."
            ),
        )
    ]


def rule_telemetry_off_path(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Alert when drone telemetry reports a zone outside EXPECTED_PATROL_ROUTE."""
    _ = memory
    if frame.telemetry.zone in config.EXPECTED_PATROL_ROUTE:
        return []

    return [
        _make_alert(
            frame=frame,
            rule="TELEMETRY_OFF_PATH",
            severity="low",
            zone=frame.telemetry.zone,
            entity="drone",
            message=f"Drone off expected patrol path in zone '{frame.telemetry.zone}', {frame.timestamp}.",
            recommended_action="Recalibrate GPS waypoint and steer drone back onto expected patrol route.",
        )
    ]


RuleFunc = Callable[[Frame, EntityMemory], List[Alert]]

ALL_RULES: tuple[RuleFunc, ...] = (
    rule_loitering,
    rule_after_hours_presence,
    rule_repeat_vehicle,
    rule_restricted_zone,
    rule_telemetry_battery,
    rule_telemetry_altitude,
    rule_telemetry_off_path,
)


def evaluate_frame(frame: Frame, memory: EntityMemory) -> List[Alert]:
    """Run all alert rules for one frame; callers must run memory.update(frame) first."""
    alerts: List[Alert] = []
    for rule_fn in ALL_RULES:
        alerts.extend(rule_fn(frame, memory))
    return alerts

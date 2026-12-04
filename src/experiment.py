"""Stateless vs. stateful evaluation and edge-triage scaling analysis."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

from src import config
from src.analyser import analyse_frame
from src.loader import load_all_scenarios
from src.memory import EntityMemory
from src.models import Alert, Frame, Scenario
from src.rules import (
    evaluate_frame,
    format_entity_name,
    is_after_hours,
    rule_telemetry_altitude,
    rule_telemetry_off_path,
)

# Ground-truth expected (rule, timestamp) pairs for each scenario
EXPECTED_ALERTS: Dict[str, List[Tuple[str, str]]] = {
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


def run_stateless(scenario: Scenario) -> List[Alert]:
    """Evaluate every frame independently with zero cross-frame memory.

    Without memory, the stateless baseline:
      - Cannot detect repeat vehicles or multi-frame loitering duration.
      - Uses naive single-frame keyword/zone rules (e.g., person at main_gate -> alert),
        causing false positives on daytime deliveries.
      - Re-fires after-hours, restricted-zone, and low-battery alerts on every matching frame.
    """
    alerts: List[Alert] = []
    empty_mem = EntityMemory()

    for raw_frame in scenario.frames:
        frame = analyse_frame(raw_frame)
        after_hours = is_after_hours(frame.timestamp)

        # Telemetry rules without stateful crossing memory
        if frame.telemetry.dock_status != "docked":
            bat = frame.telemetry.battery_pct
            if bat < config.BATTERY_CRITICAL_PCT:
                alerts.append(
                    Alert(
                        alert_id=f"stateless_bat_crit_f{frame.frame_id}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        rule="TELEMETRY_BATTERY",
                        severity="critical",
                        zone=frame.telemetry.zone,
                        entity="drone",
                        message=f"Battery critical ({bat:.0f}%).",
                        recommended_action="Return to dock.",
                    )
                )
            elif bat < config.BATTERY_LOW_PCT:
                alerts.append(
                    Alert(
                        alert_id=f"stateless_bat_low_f{frame.frame_id}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        rule="TELEMETRY_BATTERY",
                        severity="high",
                        zone=frame.telemetry.zone,
                        entity="drone",
                        message=f"Low battery ({bat:.0f}%).",
                        recommended_action="Return to dock.",
                    )
                )

        alerts.extend(rule_telemetry_altitude(frame, empty_mem))
        alerts.extend(rule_telemetry_off_path(frame, empty_mem))

        for obj in frame.objects:
            if after_hours and obj.zone != "dock":
                alerts.append(
                    Alert(
                        alert_id=f"stateless_ah_f{frame.frame_id}_{obj.label}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        rule="AFTER_HOURS_PRESENCE",
                        severity="high",
                        zone=obj.zone,
                        entity=obj.label,
                        message=f"After-hours {obj.type}: {format_entity_name(obj)}.",
                        recommended_action="Verify authorization.",
                    )
                )

            if obj.zone in config.RESTRICTED_ZONES and (
                obj.type == "person"
                or (obj.type == "vehicle" and obj.label not in config.KNOWN_VEHICLES)
            ):
                alerts.append(
                    Alert(
                        alert_id=f"stateless_rz_f{frame.frame_id}_{obj.label}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        rule="RESTRICTED_ZONE",
                        severity="critical",
                        zone=obj.zone,
                        entity=obj.label,
                        message=f"Restricted zone {obj.zone} breach.",
                        recommended_action="Respond immediately.",
                    )
                )

            # Naive single-frame person-at-gate heuristic (cannot measure duration or delivery context)
            if obj.type == "person" and obj.zone in config.HIGH_PRIORITY_ZONES and not after_hours:
                alerts.append(
                    Alert(
                        alert_id=f"stateless_naive_gate_f{frame.frame_id}_{obj.label}",
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        rule="NAIVE_GATE_PERSON",
                        severity="medium",
                        zone=obj.zone,
                        entity=obj.label,
                        message=f"Person at {obj.zone} (single-frame check).",
                        recommended_action="Inspect camera feed.",
                    )
                )

    return alerts


def run_stateful(scenario: Scenario) -> List[Alert]:
    """Run the full stateful pipeline (analyse -> memory -> rules)."""
    memory = EntityMemory()
    alerts: List[Alert] = []
    for raw_frame in scenario.frames:
        frame = analyse_frame(raw_frame)
        memory.update(frame)
        alerts.extend(evaluate_frame(frame, memory))
    return alerts


def _score_alerts(
    actual: List[Alert],
    expected_pairs: List[Tuple[str, str]],
) -> Dict[str, Any]:
    """Compute TP, FP, FN, precision, recall, and missed details using multiset matching."""
    actual_counts = Counter((a.rule, a.timestamp) for a in actual)
    expected_counts = Counter(expected_pairs)

    tp = sum((actual_counts & expected_counts).values())
    fp = sum((actual_counts - expected_counts).values())
    fn = sum((expected_counts - actual_counts).values())

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    missed = [f"{r}@{t}" for (r, t), cnt in (expected_counts - actual_counts).items() for _ in range(cnt)]
    false_list = [f"{r}@{t}" for (r, t), cnt in (actual_counts - expected_counts).items() for _ in range(cnt)]
    return {
        "raised": len(actual),
        "expected": len(expected_pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "missed": ", ".join(missed) if missed else "-",
        "false_alerts": ", ".join(false_list) if false_list else "-",
    }


def run_experiment() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compare stateless vs. stateful performance across all scenarios plus overall metrics."""
    scenarios = load_all_scenarios(config.SCENARIOS_DIR)
    rows: List[Dict[str, Any]] = []

    totals = {
        "stateless": {"tp": 0, "fp": 0, "fn": 0},
        "stateful": {"tp": 0, "fp": 0, "fn": 0},
    }

    for sid, scenario in sorted(scenarios.items()):
        expected = EXPECTED_ALERTS.get(sid, [])
        stateless_scores = _score_alerts(run_stateless(scenario), expected)
        stateful_scores = _score_alerts(run_stateful(scenario), expected)

        for key in ("tp", "fp", "fn"):
            totals["stateless"][key] += stateless_scores[key]
            totals["stateful"][key] += stateful_scores[key]

        rows.append(
            {
                "scenario_id": sid,
                "expected_alerts": len(expected),
                "stateless_raised": stateless_scores["raised"],
                "stateless_tp": stateless_scores["tp"],
                "stateless_fp": stateless_scores["fp"],
                "stateless_missed": stateless_scores["missed"],
                "stateless_false": stateless_scores["false_alerts"],
                "stateful_raised": stateful_scores["raised"],
                "stateful_tp": stateful_scores["tp"],
                "stateful_fp": stateful_scores["fp"],
                "stateful_missed": stateful_scores["missed"],
                "stateful_false": stateful_scores["false_alerts"],
            }
        )

    summary: Dict[str, Any] = {}
    for mode in ("stateless", "stateful"):
        tp, fp, fn = totals[mode]["tp"], totals[mode]["fp"], totals[mode]["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        summary[mode] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
        }

    return rows, summary


def _frame_signature(frame: Frame) -> Tuple[str, Tuple[Tuple[str, str, str, str], ...]]:
    """Build a comparable (description, objects) signature for edge-triage deduplication."""
    objs = tuple(sorted((o.type, o.label, o.zone, o.activity) for o in frame.objects))
    return (frame.description.strip(), objs)


def _object_state_signature(frame: Frame) -> Tuple[Tuple[str, str, str], ...]:
    """Build an object+zone state signature for 1-fps continuous patrol simulation."""
    return tuple(sorted((o.type, o.label, o.zone) for o in frame.objects))


def compute_scaling_estimate() -> Dict[str, Any]:
    """Estimate VLM call reduction from edge triage at 1 fps (86,400 frames/day)."""
    scenarios = load_all_scenarios(config.SCENARIOS_DIR)
    total_frames = 0
    exact_kept = 0
    state_kept = 0

    for scenario in scenarios.values():
        prev_exact = None
        prev_state = None
        for raw_frame in scenario.frames:
            frame = analyse_frame(raw_frame)
            total_frames += 1

            sig_exact = _frame_signature(frame)
            if sig_exact != prev_exact:
                exact_kept += 1
            prev_exact = sig_exact

            sig_state = _object_state_signature(frame)
            if sig_state != prev_state:
                state_kept += 1
            prev_state = sig_state

    # Extrapolate 1-fps (60s/frame) continuous stream from sampled 1-min windows:
    # At 1 fps, each 1-minute window represents 60 frames; edge triage forwards 1 frame
    # only when (object/zone state) changes instead of all 60 frames.
    frames_per_day_1fps = 86_400
    sampled_state_ratio = state_kept / total_frames if total_frames else 1.0
    # In a 1-fps stream where each minute holds steady for 60 frames, only state transitions trigger VLM
    vlm_calls_per_day_1fps = round((frames_per_day_1fps / 60.0) * sampled_state_ratio)
    reduction_pct = round((1.0 - (vlm_calls_per_day_1fps / frames_per_day_1fps)) * 100.0, 2)

    return {
        "sampled_total_frames": total_frames,
        "sampled_exact_kept": exact_kept,
        "sampled_state_transition_kept": state_kept,
        "sampled_state_reduction_pct": round((1.0 - sampled_state_ratio) * 100.0, 1),
        "frames_per_day_1fps": frames_per_day_1fps,
        "vlm_calls_per_day_edge_triage": vlm_calls_per_day_1fps,
        "daily_reduction_pct": reduction_pct,
    }


def _main() -> None:
    """Print experiment comparison table and scaling estimate."""
    rows, summary = run_experiment()
    print("=== Stateless vs Stateful Experiment ===")
    for row in rows:
        print(
            f"{row['scenario_id']}: exp={row['expected_alerts']} | "
            f"stateless(raised={row['stateless_raised']}, tp={row['stateless_tp']}, fp={row['stateless_fp']}, "
            f"missed={row['stateless_missed']}) | "
            f"stateful(raised={row['stateful_raised']}, tp={row['stateful_tp']}, fp={row['stateful_fp']}, "
            f"missed={row['stateful_missed']})"
        )
    print("\nOverall Metrics:", summary)
    print("Scaling Estimate:", compute_scaling_estimate())


if __name__ == "__main__":
    _main()

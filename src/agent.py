"""Grounded Q&A agent (Groq tool-calling + deterministic fallback) and patrol summary."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src import config
from src.index import (
    get_alerts,
    get_all_frames,
    get_entity_timeline,
    list_objects,
    query_by_object,
    query_by_time,
    query_by_zone,
    search_text,
)
from src.llm import generate_text, get_llm_error, read_cache
from src.memory import EntityMemory
from src.models import Alert

_TIME_RE = re.compile(r"\b(\d{2}:\d{2})\b")

_CAPABILITIES_MSG = (
    "I can only answer questions grounded in this patrol's indexed frames, objects, "
    "telemetry, and alerts—such as: 'What objects were in the video?', 'Show all truck events', "
    "'When did the blue truck appear?', 'Why was the midnight alert raised?', or "
    "'Was the drone's battery ever low?'."
)


def _format_label(label: str) -> str:
    """Convert snake_case object label to readable text."""
    return label.replace("_", " ").capitalize()


def _extract_object_term(question: str) -> Optional[str]:
    """Extract a target object/vehicle/person search phrase from a user question."""
    q = question.lower()
    for phrase in (
        "blue ford f150",
        "blue ford",
        "ford f150",
        "blue truck",
        "delivery van",
        "sprinter",
        "black sedan",
        "sedan",
        "truck",
        "pickup",
        "van",
        "vehicle",
        "gardener",
        "courier",
        "person",
    ):
        if phrase in q:
            return phrase.replace("blue truck", "blue ford")
    return None


def _extract_zone(question: str) -> Optional[str]:
    """Extract a valid zone identifier mentioned in the question."""
    q = question.lower()
    for zone in config.VALID_ZONES:
        if zone in q or zone.replace("_", " ") in q:
            return zone
    return None


def _answer_battery(scenario_id: str, db_path: Path) -> Tuple[str, List[str]]:
    """Answer battery status questions using telemetry frames and BATTERY alerts."""
    frames = get_all_frames(scenario_id, db_path=db_path)
    if not frames:
        return "No indexed telemetry frames found for this scenario.", []

    min_frame = min(frames, key=lambda f: f["battery_pct"])
    alerts = [a for a in get_alerts(scenario_id, db_path=db_path) if a["rule"] == "TELEMETRY_BATTERY"]
    citations = [f"Frame #{min_frame['frame_id']} ({min_frame['timestamp']})"]

    if alerts:
        parts = [f"{a['severity'].upper()} at Frame #{a['frame_id']} ({a['timestamp']}): {a['message']}" for a in alerts]
        for a in alerts:
            cit = f"Frame #{a['frame_id']} ({a['timestamp']})"
            if cit not in citations:
                citations.append(cit)
        return (
            f"Yes—battery dropped to a minimum of {min_frame['battery_pct']:.0f}% "
            f"(Frame #{min_frame['frame_id']}, {min_frame['timestamp']}). "
            + " ".join(parts),
            citations,
        )

    return (
        f"No—the drone's battery stayed above the {config.BATTERY_LOW_PCT:.0f}% low threshold "
        f"(minimum recorded: {min_frame['battery_pct']:.0f}% at Frame #{min_frame['frame_id']}, "
        f"{min_frame['timestamp']}).",
        citations,
    )


def _answer_altitude(scenario_id: str, db_path: Path) -> Tuple[str, List[str]]:
    """Answer altitude questions using indexed telemetry and TELEMETRY_ALTITUDE alerts."""
    frames = get_all_frames(scenario_id, db_path=db_path)
    if not frames:
        return "No indexed telemetry frames found for this scenario.", []

    max_frame = max(frames, key=lambda f: f["altitude_m"])
    alerts = [a for a in get_alerts(scenario_id, db_path=db_path) if a["rule"] == "TELEMETRY_ALTITUDE"]
    citations = [f"Frame #{max_frame['frame_id']} ({max_frame['timestamp']})"]
    if alerts:
        details = "; ".join(f"Frame #{a['frame_id']} ({a['timestamp']}): {a['message']}" for a in alerts)
        return f"Yes—altitude alert(s) triggered: {details}", citations
    return (
        f"No altitude alerts were raised; peak altitude was {max_frame['altitude_m']:.1f}m "
        f"at Frame #{max_frame['frame_id']} ({max_frame['timestamp']}).",
        citations,
    )


def _answer_objects_list(scenario_id: str, db_path: Path) -> Tuple[str, List[str]]:
    """List all distinct objects detected in the scenario with frame citations."""
    objs = list_objects(scenario_id, db_path=db_path)
    if not objs:
        frames = get_all_frames(scenario_id, db_path=db_path)
        cit = f"Frames #1-#{len(frames)}" if frames else ""
        return "No vehicles or persons were detected during this patrol.", [cit] if cit else []

    lines: List[str] = []
    citations: List[str] = []
    for obj in objs:
        timeline = get_entity_timeline(scenario_id, obj["label"], db_path=db_path)
        refs = ", ".join(f"Frame #{t['frame_id']} ({t['timestamp']})" for t in timeline)
        citations.extend(f"Frame #{t['frame_id']} ({t['timestamp']})" for t in timeline)
        zones = (obj["zones"] or "").replace("_", " ")
        lines.append(
            f"- **{_format_label(obj['label'])}** ({obj['type']}): {obj['appearances']} frame(s) "
            f"in {zones} [{refs}]"
        )
    return "Detected objects in this patrol:\n" + "\n".join(lines), citations


def _answer_object_events(scenario_id: str, term: str, db_path: Path, count_only: bool = False) -> Tuple[str, List[str]]:
    """Answer timeline or event queries for a specific object/vehicle/person."""
    rows = query_by_object(scenario_id, term, db_path=db_path)
    if not rows:
        return f"No sightings matching '{term}' were indexed in this scenario.", []

    citations = [f"Frame #{r['frame_id']} ({r['timestamp']})" for r in rows]
    lines = [
        f"- Frame #{r['frame_id']} ({r['timestamp']}) at {r['zone'].replace('_', ' ')}: "
        f"{_format_label(r['label'])} ({r['activity']})"
        for r in rows
    ]
    if count_only:
        unique_labels = sorted({r["label"] for r in rows})
        header = f"Found {len(rows)} frame sighting(s) for {', '.join(_format_label(l) for l in unique_labels)}:"
    else:
        header = f"Sightings matching '{term}' ({len(rows)} frame(s)):"
    return header + "\n" + "\n".join(lines), citations


def _answer_alerts(scenario_id: str, question: str, db_path: Path) -> Tuple[str, List[str]]:
    """Answer why/what alert questions from indexed alerts."""
    alerts = get_alerts(scenario_id, db_path=db_path)
    if not alerts:
        return "No security or telemetry alerts were raised in this scenario.", []

    q = question.lower()
    filtered = alerts
    if "midnight" in q or "loiter" in q:
        subset = [a for a in alerts if a["rule"] in ("LOITERING", "AFTER_HOURS_PRESENCE")]
        if subset:
            filtered = subset
    elif "restricted" in q or "server" in q or "fuel" in q or "breach" in q:
        subset = [a for a in alerts if a["rule"] == "RESTRICTED_ZONE"]
        if subset:
            filtered = subset

    citations = [f"Frame #{a['frame_id']} ({a['timestamp']})" for a in filtered]
    lines = [
        f"- **[{a['severity'].upper()}] {a['rule']}** at Frame #{a['frame_id']} ({a['timestamp']}, "
        f"{a['zone'].replace('_', ' ')}): {a['message']} *Recommended action:* {a['recommended_action']}"
        for a in filtered
    ]
    return "Alert breakdown:\n" + "\n".join(lines), citations


def answer_deterministic(
    scenario_id: str,
    question: str,
    db_path: Path = config.DB_PATH,
) -> Dict[str, Any]:
    """Route a question deterministically to index queries and format a grounded answer."""
    q = question.strip().lower()
    if not q:
        return {"answer": _CAPABILITIES_MSG, "citations": [], "mode": "fallback", "tools_used": []}

    # 1. Battery / altitude telemetry intents
    if "battery" in q or "charge" in q or "power" in q:
        ans, cits = _answer_battery(scenario_id, db_path)
        return {"answer": ans, "citations": cits, "mode": "fallback", "tools_used": ["get_all_frames", "get_alerts"]}

    if "altitude" in q or "height" in q or "high did" in q:
        ans, cits = _answer_altitude(scenario_id, db_path)
        return {"answer": ans, "citations": cits, "mode": "fallback", "tools_used": ["get_all_frames", "get_alerts"]}

    # 2. Objects-list intent ("What objects were in the video?")
    if any(p in q for p in ("what objects", "which objects", "list objects", "what was in the video", "anything in the video")):
        ans, cits = _answer_objects_list(scenario_id, db_path)
        return {"answer": ans, "citations": cits, "mode": "fallback", "tools_used": ["list_objects", "get_entity_timeline"]}

    # 3. Midnight/loitering event intent ("Show all midnight events")
    if ("midnight" in q or "after-hours" in q) and any(p in q for p in ("show", "all", "list", "events")):
        alerts = get_alerts(scenario_id, db_path=db_path)
        subset = [a for a in alerts if a["rule"] in ("LOITERING", "AFTER_HOURS_PRESENCE")]
        if not subset:
            return {
                "answer": "No midnight or after-hours loitering events were raised in this patrol.",
                "citations": [],
                "mode": "fallback",
                "tools_used": ["get_alerts"],
            }
        cits = [f"Frame #{a['frame_id']} ({a['timestamp']})" for a in subset]
        lines = [
            f"- **[{a['severity'].upper()}] {a['rule']}** at Frame #{a['frame_id']} ({a['timestamp']}, {a['zone'].replace('_', ' ')}): {a['message']}"
            for a in subset
        ]
        return {
            "answer": "Midnight and after-hours events:\n" + "\n".join(lines),
            "citations": cits,
            "mode": "fallback",
            "tools_used": ["get_alerts"],
        }

    # 4. Alert explanation intent ("Why was the midnight alert raised?")
    if any(p in q for p in ("alert", "why was", "warning", "critical", "loiter", "breach", "alarm")):
        ans, cits = _answer_alerts(scenario_id, question, db_path)
        return {"answer": ans, "citations": cits, "mode": "fallback", "tools_used": ["get_alerts"]}

    # 5. Object / timeline / count intent ("Show all truck events", "When did the blue truck appear?")
    obj_term = _extract_object_term(q)
    if obj_term:
        count_only = any(p in q for p in ("how many", "count", "times"))
        ans, cits = _answer_object_events(scenario_id, obj_term, db_path, count_only=count_only)
        return {"answer": ans, "citations": cits, "mode": "fallback", "tools_used": ["query_by_object"]}

    # 6. Time-window intent ("between 10:00 and 12:00")
    times = _TIME_RE.findall(q)
    if len(times) >= 2:
        rows = query_by_time(scenario_id, times[0], times[1], db_path=db_path)
        if not rows:
            return {
                "answer": f"No frames found between {times[0]} and {times[1]}.",
                "citations": [],
                "mode": "fallback",
                "tools_used": ["query_by_time"],
            }
        cits = [f"Frame #{r['frame_id']} ({r['timestamp']})" for r in rows]
        lines = [f"- Frame #{r['frame_id']} ({r['timestamp']}, {r['zone']}): {r['description']}" for r in rows]
        return {
            "answer": f"Frames between {times[0]} and {times[1]}:\n" + "\n".join(lines),
            "citations": cits,
            "mode": "fallback",
            "tools_used": ["query_by_time"],
        }

    # 7. Zone intent
    zone = _extract_zone(q)
    if zone:
        rows = query_by_zone(scenario_id, zone, db_path=db_path)
        cits = [f"Frame #{r['frame_id']} ({r['timestamp']})" for r in rows]
        if not rows:
            return {"answer": f"No frames recorded for zone '{zone}'.", "citations": [], "mode": "fallback", "tools_used": ["query_by_zone"]}
        lines = [f"- Frame #{r['frame_id']} ({r['timestamp']}): {r['description']}" for r in rows]
        return {
            "answer": f"Activity in {zone.replace('_', ' ')} ({len(rows)} frame(s)):\n" + "\n".join(lines),
            "citations": cits,
            "mode": "fallback",
            "tools_used": ["query_by_zone"],
        }

    # 8. FTS5 search only for security/patrol keywords; otherwise politely state capabilities
    if any(w in q for w in ("frame", "patrol", "dock", "hoodie", "vest", "keypad", "parcel", "dropbox")):
        rows = search_text(scenario_id, question, db_path=db_path)
        if rows:
            cits = [f"Frame #{r['frame_id']} ({r['timestamp']})" for r in rows]
            lines = [f"- Frame #{r['frame_id']} ({r['timestamp']}): {r['description']}" for r in rows]
            return {
                "answer": "Matching indexed frames:\n" + "\n".join(lines),
                "citations": cits,
                "mode": "fallback",
                "tools_used": ["search_text"],
            }

    return {"answer": _CAPABILITIES_MSG, "citations": [], "mode": "fallback", "tools_used": []}


def answer_question(
    scenario_id: str,
    question: str,
    db_path: Path = config.DB_PATH,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Answer a follow-up question grounded in SQLite index tools (LLM Mode A or Fallback Mode B)."""
    provider = config.get_active_llm_provider()
    if not use_llm or not provider:
        return answer_deterministic(scenario_id, question, db_path=db_path)

    called_tools: List[str] = []

    def tool_query_by_time(start: str, end: str) -> List[Dict[str, Any]]:
        """Query frames within [start, end] HH:MM timestamps."""
        called_tools.append("query_by_time")
        return query_by_time(scenario_id, start, end, db_path=db_path)

    def tool_query_by_object(object_term: str) -> List[Dict[str, Any]]:
        """Query object sightings matching a term such as truck, person, or blue ford."""
        called_tools.append("query_by_object")
        return query_by_object(scenario_id, object_term, db_path=db_path)

    def tool_query_by_zone(zone: str) -> List[Dict[str, Any]]:
        """Query frames and observations for a specific property zone."""
        called_tools.append("query_by_zone")
        return query_by_zone(scenario_id, zone, db_path=db_path)

    def tool_search_text(query: str) -> List[Dict[str, Any]]:
        """Full-text search across frame descriptions and object labels."""
        called_tools.append("search_text")
        return search_text(scenario_id, query, db_path=db_path)

    def tool_list_objects() -> List[Dict[str, Any]]:
        """List all distinct detected objects, counts, zones, and timestamps."""
        called_tools.append("list_objects")
        return list_objects(scenario_id, db_path=db_path)

    def tool_get_alerts(min_severity: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get alerts raised in this scenario, optionally filtered by min_severity."""
        called_tools.append("get_alerts")
        return get_alerts(scenario_id, min_severity=min_severity, db_path=db_path)

    def tool_get_entity_timeline(label: str) -> List[Dict[str, Any]]:
        """Get chronological timeline for a specific object label."""
        called_tools.append("get_entity_timeline")
        return get_entity_timeline(scenario_id, label, db_path=db_path)

    def tool_get_telemetry_summary() -> Dict[str, Any]:
        """Get min/max battery and altitude summary across all frames."""
        called_tools.append("get_all_frames")
        frames = get_all_frames(scenario_id, db_path=db_path)
        if not frames:
            return {}
        min_bat = min(frames, key=lambda f: f["battery_pct"])
        max_alt = max(frames, key=lambda f: f["altitude_m"])
        return {
            "total_frames": len(frames),
            "min_battery_pct": min_bat["battery_pct"],
            "min_battery_frame": f"Frame #{min_bat['frame_id']} ({min_bat['timestamp']})",
            "max_altitude_m": max_alt["altitude_m"],
            "max_altitude_frame": f"Frame #{max_alt['frame_id']} ({max_alt['timestamp']})",
        }

    prompt = (
        f"You are a Drone Security Analyst Agent answering questions for scenario '{scenario_id}'.\n"
        "You MUST use the provided index tools to look up facts—never answer from memory or guess.\n"
        "Always cite specific Frame #id and HH:MM timestamps in your answer.\n"
        "If the question is unrelated to the drone patrol data, state what patrol questions you can answer.\n\n"
        f"User question: {question}"
    )

    llm_answer = generate_text(
        prompt,
        cache_name=f"qa_{scenario_id}_{abs(hash(question.strip().lower())) % 1000000}",
        tools=[
            tool_query_by_time,
            tool_query_by_object,
            tool_query_by_zone,
            tool_search_text,
            tool_list_objects,
            tool_get_alerts,
            tool_get_entity_timeline,
            tool_get_telemetry_summary,
        ],
    )
    if llm_answer:
        citations = re.findall(r"Frame #\d+\s*\(\d{2}:\d{2}\)", llm_answer)
        return {
            "answer": llm_answer,
            "citations": citations,
            "mode": provider,
            "tools_used": sorted(set(called_tools)),
        }

    fallback = answer_deterministic(scenario_id, question, db_path=db_path)
    llm_error = get_llm_error()
    if llm_error:
        fallback["llm_error"] = llm_error
    return fallback


def build_fallback_summary(
    scenario_id: str,
    title: str,
    frame_count: int,
    memory: EntityMemory,
    alerts: List[Alert],
) -> str:
    """Build a deterministic one-sentence summary from memory and alert counts."""
    mem_summary = memory.summary()
    entities = mem_summary["entities"]
    if entities:
        ent_desc = ", ".join(
            f"{e['label'].replace('_', ' ')} ({e['visits']} visit{'s' if e['visits'] != 1 else ''})"
            for e in entities
        )
    else:
        ent_desc = "no persons or vehicles"

    non_info_alerts = [a for a in alerts if a.severity != "info"]
    if non_info_alerts:
        top_sev = max(
            (a.severity for a in non_info_alerts),
            key=lambda s: config.SEVERITY_LEVELS.index(s),
        )
        rules = ", ".join(dict.fromkeys(a.rule for a in non_info_alerts))
        alert_text = f"triggered {len(non_info_alerts)} alert(s) (peak {top_sev}: {rules})"
    elif alerts:
        alert_text = f"logged {len(alerts)} informational notice(s) with zero security alerts"
    else:
        alert_text = "completed cleanly with zero alerts"

    return (
        f"Across {frame_count} patrol frames for '{title}' ({scenario_id}), "
        f"the drone observed {ent_desc} and {alert_text}."
    )


def summarize_scenario(
    scenario_id: str,
    title: str,
    frame_count: int,
    memory: EntityMemory,
    alerts: List[Alert],
    use_llm: bool = True,
) -> Dict[str, str]:
    """Return a one-sentence scenario summary (cached Groq or deterministic fallback)."""
    cache_name = f"summary_{scenario_id}"
    fallback = build_fallback_summary(scenario_id, title, frame_count, memory, alerts)

    if use_llm:
        cached = read_cache("", cache_name=cache_name)
        if cached:
            return {"summary": cached, "mode": "cached"}

        provider = config.get_active_llm_provider()
        if provider:
            prompt = (
                "Write ONE concise sentence summarizing this drone security patrol based ONLY on this JSON:\n"
                + json.dumps(
                    {
                        "scenario_id": scenario_id,
                        "title": title,
                        "frame_count": frame_count,
                        "entities": memory.summary()["entities"],
                        "alerts": [
                            {"timestamp": a.timestamp, "rule": a.rule, "severity": a.severity, "message": a.message}
                            for a in alerts
                        ],
                    }
                )
            )
            generated = generate_text(prompt, cache_name=cache_name)
            if generated:
                return {"summary": generated, "mode": provider}

    return {"summary": fallback, "mode": "fallback"}

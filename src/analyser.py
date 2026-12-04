"""Frame analyser: extracts structured DetectedObject entries from frame descriptions."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List

from src import config
from src.models import DetectedObject, Frame

_FULL_FRAME_CLEAR_RE = re.compile(
    r"\b(?:no activity|no movement|no vehicles?\s+or\s+persons?|no persons?|no one|"
    r"no unauthorized entry|empty|undisturbed|no breach|no tampering|"
    r"has departed|have departed|walk(?:s|ed|ing)? away|driv(?:e|es|ing) away|drove away|"
    r"no longer|clear after|gate clear|driveway clear|backyard clear|apron clear|"
    r"yard clear|sector clear|verified clear|remains clear|area remains clear)\b",
    re.IGNORECASE,
)

_NO_VEHICLE_RE = re.compile(r"\bwith\s+no\s+vehicles?(?:\s+nearby)?\b|\bno\s+vehicles?\b", re.IGNORECASE)

_VEHICLE_PATTERNS = (
    (
        re.compile(r"\b(?:(blue|white|black|brown|red|silver|grey|gray)\s+)?ford\s+f[- ]?150\b", re.I),
        "Ford",
        "F150",
    ),
    (
        re.compile(r"\b(?:(blue|white|black|brown|red|silver|grey|gray)\s+)?(?:mercedes\s+)?sprinter(?:\s+van)?\b", re.I),
        "Mercedes",
        "Sprinter",
    ),
    (
        re.compile(
            r"\b(blue|white|black|brown|red|silver|grey|gray)\s+"
            r"(delivery\s+van|van|pickup\s+truck|pickup|truck|sedan|suv|car|vehicle)\b",
            re.I,
        ),
        "Unknown",
        None,
    ),
)

_CLOTHING_COLORS = (
    "dark",
    "light",
    "black",
    "white",
    "blue",
    "red",
    "green",
    "brown",
    "grey",
    "gray",
    "yellow",
    "orange",
    "navy",
    "tan",
    "beige",
)

_PERSON_CLOTHING_RE = re.compile(
    rf"\b(?:person|individual|gardener|courier|man|woman|intruder)\s+in\s+(?:a\s+)?"
    rf"(?:({'|'.join(_CLOTHING_COLORS)})\s+)?({'|'.join(config.GARMENTS)})\b",
    re.IGNORECASE,
)
_PERSON_PLAIN_RE = re.compile(r"\b(person|individual|gardener|courier|intruder)\b", re.I)

_ZONE_PHRASES: Dict[str, str] = {
    "main gate": "main_gate",
    "server room": "server_room",
    "fuel store": "fuel_store",
    "perimeter fence": "perimeter_fence",
    "outer perimeter": "outer_perimeter",
    "driveway": "driveway",
    "garage": "garage",
    "backyard": "backyard",
    "roof": "roof",
    "dock": "dock",
}

_ACTIVITIES = (
    "tampering",
    "crouching",
    "pacing",
    "standing",
    "looking",
    "lingering",
    "delivering",
    "gardening",
    "entering",
    "exiting",
    "parking",
    "parked",
    "idling",
    "walking",
    "pulling",
)


def _slugify(text: str) -> str:
    """Convert a phrase to a lowercase underscore identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def _infer_zone(description: str, fallback_zone: str) -> str:
    """Infer a valid zone name from text description, else use telemetry zone."""
    lowered = description.lower()
    for phrase, zone_id in _ZONE_PHRASES.items():
        if phrase in lowered and zone_id in config.VALID_ZONES:
            return zone_id
    return fallback_zone


def _infer_activity(description: str) -> str:
    """Infer an activity verb from frame description text."""
    lowered = description.lower()
    for act in _ACTIVITIES:
        if re.search(rf"\b{re.escape(act)}\b", lowered):
            return act
    return "present"


def parse_description(description: str, default_zone: str) -> List[DetectedObject]:
    """Deterministically parse free-text frame description into DetectedObject entries."""
    if not description or _FULL_FRAME_CLEAR_RE.search(description):
        return []

    zone = _infer_zone(description, default_zone)
    activity = _infer_activity(description)
    results: List[DetectedObject] = []
    seen_labels: set[str] = set()

    # 1. Extract vehicles (strip "no vehicle" clauses before matching)
    vehicle_text = _NO_VEHICLE_RE.sub("", description)
    for pattern, default_make, default_model in _VEHICLE_PATTERNS:
        for match in pattern.finditer(vehicle_text):
            color = (match.group(1) or "unknown").lower()
            if default_model is not None:
                make = default_make
                model = default_model
                label = f"{color}_{_slugify(make)}_{_slugify(model)}"
            else:
                raw_kind = match.group(2).strip()
                make = default_make
                model = raw_kind.title()
                label = f"{color}_{_slugify(raw_kind)}"
            if label not in seen_labels:
                seen_labels.add(label)
                results.append(
                    DetectedObject(
                        type="vehicle",
                        label=label,
                        zone=zone,
                        activity=activity,
                        attributes={"color": color, "make": make, "model": model},
                    )
                )

    # 2. Extract persons using optional colour word + GARMENTS vocabulary
    clothing_matched = False
    for match in _PERSON_CLOTHING_RE.finditer(description):
        clothing_matched = True
        color_word = (match.group(1) or "").strip().lower()
        garment = match.group(2).strip().lower()
        clothing = f"{color_word} {garment}".strip()
        label = f"person_{_slugify(clothing)}"
        if label not in seen_labels:
            seen_labels.add(label)
            results.append(
                DetectedObject(
                    type="person",
                    label=label,
                    zone=zone,
                    activity=activity,
                    attributes={"clothing": clothing},
                )
            )

    if not clothing_matched:
        plain = _PERSON_PLAIN_RE.search(description)
        if plain:
            role = plain.group(1).lower()
            label = f"person_{role}" if role != "person" else "person_unknown"
            if label not in seen_labels:
                seen_labels.add(label)
                results.append(
                    DetectedObject(
                        type="person",
                        label=label,
                        zone=zone,
                        activity=activity,
                        attributes={"clothing": "unspecified"},
                    )
                )

    return results


def analyse_frame(frame: Frame, use_llm: bool = False) -> Frame:
    """Return a Frame with structured objects, preserving ground-truth detections if present."""
    if frame.objects:
        return replace(frame, objects=list(frame.objects))

    _ = use_llm
    parsed = parse_description(frame.description, frame.telemetry.zone)
    return replace(frame, objects=parsed)


def analyse_frames(frames: List[Frame], use_llm: bool = False) -> List[Frame]:
    """Analyse an ordered sequence of frames."""
    return [analyse_frame(frame, use_llm=use_llm) for frame in frames]

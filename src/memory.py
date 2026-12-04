"""Cross-frame entity memory for tracking visits, zone transitions, and dwell time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src import config
from src.loader import parse_hhmm
from src.models import DetectedObject, Frame


@dataclass
class EntityTrack:
    """Persistent cross-frame state for a single detected entity."""

    entity_type: str
    label: str
    first_seen: str
    last_seen: str
    current_zone: str
    visits: int = 1
    consecutive_frames_in_current_zone: int = 1
    appearances: List[Dict[str, Any]] = field(default_factory=list)
    total_dwell_by_zone: Dict[str, int] = field(default_factory=dict)
    attributes: Dict[str, str] = field(default_factory=dict)
    last_seq: int = 0
    last_minutes: int = 0


class EntityMemory:
    """Maintains cross-frame entity tracks across an entire patrol scenario."""

    def __init__(self) -> None:
        """Initialize empty entity memory."""
        self._tracks: Dict[Tuple[str, str], EntityTrack] = {}
        self._seq: int = 0
        self.rule_flags: set[str] = set()

    def update(self, frame: Frame) -> None:
        """Update entity tracks from one analysed frame."""
        self._seq += 1
        curr_minutes = parse_hhmm(frame.timestamp)

        seen_in_frame: set[Tuple[str, str]] = set()
        for obj in frame.objects:
            key = (obj.type, obj.label)
            if key in seen_in_frame:
                continue
            seen_in_frame.add(key)
            self._update_single(obj, frame, curr_minutes)

        # Entities absent in this frame lose active consecutive dwell streak
        for key, track in self._tracks.items():
            if key not in seen_in_frame:
                track.consecutive_frames_in_current_zone = 0

    def _update_single(self, obj: DetectedObject, frame: Frame, curr_minutes: int) -> None:
        """Update or create an EntityTrack for one detected object."""
        key = (obj.type, obj.label)
        appearance = {
            "frame_id": frame.frame_id,
            "zone": obj.zone,
            "time": frame.timestamp,
            "activity": obj.activity,
        }

        if key not in self._tracks:
            self._tracks[key] = EntityTrack(
                entity_type=obj.type,
                label=obj.label,
                first_seen=frame.timestamp,
                last_seen=frame.timestamp,
                current_zone=obj.zone,
                visits=1,
                consecutive_frames_in_current_zone=1,
                appearances=[appearance],
                total_dwell_by_zone={obj.zone: 1},
                attributes=dict(obj.attributes),
                last_seq=self._seq,
                last_minutes=curr_minutes,
            )
            return

        track = self._tracks[key]
        gap = curr_minutes - track.last_minutes
        if gap < 0:
            gap += 1440  # handle midnight wraparound

        is_adjacent_frame = track.last_seq == (self._seq - 1)
        is_consecutive_time = gap <= config.MAX_CONSECUTIVE_GAP_MINUTES
        same_zone = obj.zone == track.current_zone

        if is_adjacent_frame and is_consecutive_time and same_zone:
            track.consecutive_frames_in_current_zone += 1
        else:
            track.consecutive_frames_in_current_zone = 1
            # A new visit starts on reappearance after absence (>=1 frame),
            # a time gap > 2 minutes, or entering a different zone.
            track.visits += 1

        track.last_seen = frame.timestamp
        track.current_zone = obj.zone
        track.appearances.append(appearance)
        track.total_dwell_by_zone[obj.zone] = track.total_dwell_by_zone.get(obj.zone, 0) + 1
        if obj.attributes:
            track.attributes.update(obj.attributes)
        track.last_seq = self._seq
        track.last_minutes = curr_minutes

    def get_entity(self, label: str) -> Optional[EntityTrack]:
        """Return the EntityTrack matching a label, or None if unseen."""
        for (_, track_label), track in self._tracks.items():
            if track_label == label:
                return track
        return None

    def get_all_entities(self) -> List[EntityTrack]:
        """Return all tracked entities in insertion order."""
        return list(self._tracks.values())

    def get_visit_count(self, label: str) -> int:
        """Return total recorded visits for an entity label (0 if unseen)."""
        track = self.get_entity(label)
        return track.visits if track else 0

    def get_dwell(self, label: str, zone: Optional[str] = None) -> int:
        """Return total frame dwell count for an entity (optionally filtered by zone)."""
        track = self.get_entity(label)
        if not track:
            return 0
        if zone is not None:
            return track.total_dwell_by_zone.get(zone, 0)
        return sum(track.total_dwell_by_zone.values())

    def summary(self) -> Dict[str, Any]:
        """Return a structured summary of all tracked entities across the scenario."""
        entities: List[Dict[str, Any]] = []
        highlights: List[str] = []

        for track in self._tracks.values():
            zones = list(track.total_dwell_by_zone.keys())
            entities.append(
                {
                    "type": track.entity_type,
                    "label": track.label,
                    "visits": track.visits,
                    "first_seen": track.first_seen,
                    "last_seen": track.last_seen,
                    "current_zone": track.current_zone,
                    "consecutive_frames_in_current_zone": track.consecutive_frames_in_current_zone,
                    "total_dwell_by_zone": dict(track.total_dwell_by_zone),
                    "attributes": dict(track.attributes),
                }
            )
            highlights.append(
                f"{track.label} ({track.entity_type}): {track.visits} visit(s), "
                f"zones={', '.join(zones)}, window={track.first_seen}-{track.last_seen}"
            )

        return {
            "total_entities": len(entities),
            "entities": entities,
            "highlights": highlights,
        }

"""SQLite + FTS5 frame-by-frame index and query interface."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src import config
from src.loader import parse_hhmm
from src.models import Alert, Frame

_OBJECT_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "truck": ("truck", "f150", "pickup", "ford"),
    "pickup": ("pickup", "f150", "truck"),
    "van": ("van", "sprinter", "delivery"),
    "car": ("car", "sedan", "suv", "vehicle"),
    "sedan": ("sedan", "car", "vehicle"),
    "vehicle": ("vehicle", "truck", "f150", "van", "sprinter", "sedan", "car"),
    "person": ("person", "gardener", "courier", "intruder"),
    "courier": ("courier", "uniform"),
    "gardener": ("gardener", "green_vest"),
}


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory set to sqlite3.Row."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create all SQLite tables, indexes, and FTS5 virtual table if missing."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                minutes_since_midnight INTEGER NOT NULL,
                description TEXT NOT NULL,
                zone TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                battery_pct REAL NOT NULL,
                dock_status TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                PRIMARY KEY (scenario_id, frame_id)
            );

            CREATE TABLE IF NOT EXISTS objects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                type TEXT NOT NULL,
                label TEXT NOT NULL,
                color TEXT NOT NULL,
                make TEXT NOT NULL,
                model TEXT NOT NULL,
                zone TEXT NOT NULL,
                activity TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                entity TEXT NOT NULL,
                event_type TEXT NOT NULL,
                zone TEXT NOT NULL,
                text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                rule TEXT NOT NULL,
                severity TEXT NOT NULL,
                zone TEXT NOT NULL,
                entity TEXT NOT NULL,
                message TEXT NOT NULL,
                recommended_action TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                scenario_id UNINDEXED,
                frame_id UNINDEXED,
                description,
                object_labels
            );

            CREATE INDEX IF NOT EXISTS idx_frames_time
                ON frames (scenario_id, minutes_since_midnight);
            CREATE INDEX IF NOT EXISTS idx_objects_label
                ON objects (scenario_id, label);
            CREATE INDEX IF NOT EXISTS idx_alerts_scenario
                ON alerts (scenario_id, frame_id);
            """
        )


def clear_scenario(scenario_id: str, db_path: Path = config.DB_PATH) -> None:
    """Delete all indexed rows for a scenario_id across all tables."""
    init_db(db_path)
    with _connect(db_path) as conn:
        for table in ("frames", "objects", "events", "alerts", "frames_fts"):
            conn.execute(f"DELETE FROM {table} WHERE scenario_id = ?", (scenario_id,))


def insert_scenario_data(
    scenario_id: str,
    frames: List[Frame],
    events: List[Dict[str, Any]],
    alerts: List[Alert],
    db_path: Path = config.DB_PATH,
) -> None:
    """Idempotently replace and index all frames, objects, events, and alerts for a scenario."""
    init_db(db_path)
    with _connect(db_path) as conn:
        for table in ("frames", "objects", "events", "alerts", "frames_fts"):
            conn.execute(f"DELETE FROM {table} WHERE scenario_id = ?", (scenario_id,))

        for frame in frames:
            minutes = parse_hhmm(frame.timestamp)
            t = frame.telemetry
            conn.execute(
                """
                INSERT INTO frames (
                    frame_id, scenario_id, timestamp, minutes_since_midnight,
                    description, zone, altitude_m, battery_pct, dock_status, lat, lon
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    scenario_id,
                    frame.timestamp,
                    minutes,
                    frame.description,
                    t.zone,
                    t.altitude_m,
                    t.battery_pct,
                    t.dock_status,
                    t.lat,
                    t.lon,
                ),
            )

            obj_labels: List[str] = []
            for obj in frame.objects:
                attrs = obj.attributes
                obj_labels.append(obj.label.replace("_", " "))
                conn.execute(
                    """
                    INSERT INTO objects (
                        frame_id, scenario_id, type, label, color, make, model, zone, activity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame.frame_id,
                        scenario_id,
                        obj.type,
                        obj.label,
                        attrs.get("color", ""),
                        attrs.get("make", ""),
                        attrs.get("model", ""),
                        obj.zone,
                        obj.activity,
                    ),
                )

            conn.execute(
                """
                INSERT INTO frames_fts (scenario_id, frame_id, description, object_labels)
                VALUES (?, ?, ?, ?)
                """,
                (scenario_id, frame.frame_id, frame.description, " ".join(obj_labels)),
            )

        for ev in events:
            conn.execute(
                """
                INSERT INTO events (
                    frame_id, scenario_id, timestamp, entity, event_type, zone, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["frame_id"],
                    scenario_id,
                    ev["timestamp"],
                    ev["entity"],
                    ev["event_type"],
                    ev["zone"],
                    ev["text"],
                ),
            )

        for alert in alerts:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, frame_id, scenario_id, timestamp, rule,
                    severity, zone, entity, message, recommended_action
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.frame_id,
                    scenario_id,
                    alert.timestamp,
                    alert.rule,
                    alert.severity,
                    alert.zone,
                    alert.entity,
                    alert.message,
                    alert.recommended_action,
                ),
            )


def _attach_objects(conn: sqlite3.Connection, scenario_id: str, frame_rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    """Convert frame rows to dicts and attach each frame's detected object labels/details."""
    if not frame_rows:
        return []
    frame_ids = [row["frame_id"] for row in frame_rows]
    placeholders = ",".join("?" for _ in frame_ids)
    obj_rows = conn.execute(
        f"""
        SELECT frame_id, type, label, color, make, model, zone, activity
        FROM objects
        WHERE scenario_id = ? AND frame_id IN ({placeholders})
        ORDER BY frame_id, id
        """,
        [scenario_id, *frame_ids],
    ).fetchall()

    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for obj in obj_rows:
        by_frame.setdefault(obj["frame_id"], []).append(dict(obj))

    results: List[Dict[str, Any]] = []
    for row in frame_rows:
        item = dict(row)
        item["objects"] = by_frame.get(row["frame_id"], [])
        results.append(item)
    return results


def get_all_frames(scenario_id: str, db_path: Path = config.DB_PATH) -> List[Dict[str, Any]]:
    """Return all indexed frames for a scenario in chronological frame order."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM frames WHERE scenario_id = ? ORDER BY frame_id",
            (scenario_id,),
        ).fetchall()
        return _attach_objects(conn, scenario_id, rows)


def get_events(scenario_id: str, db_path: Path = config.DB_PATH) -> List[Dict[str, Any]]:
    """Return all logged events for a scenario in frame order."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE scenario_id = ? ORDER BY frame_id, id",
            (scenario_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def query_by_time(
    scenario_id: str,
    start: str,
    end: str,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Return indexed frames within [start, end] HH:MM (inclusive, supports midnight wrap)."""
    init_db(db_path)
    start_min = parse_hhmm(start)
    end_min = parse_hhmm(end)

    with _connect(db_path) as conn:
        if start_min <= end_min:
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE scenario_id = ? AND minutes_since_midnight BETWEEN ? AND ?
                ORDER BY frame_id
                """,
                (scenario_id, start_min, end_min),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM frames
                WHERE scenario_id = ? AND (minutes_since_midnight >= ? OR minutes_since_midnight <= ?)
                ORDER BY frame_id
                """,
                (scenario_id, start_min, end_min),
            ).fetchall()
        return _attach_objects(conn, scenario_id, rows)


def query_by_object(
    scenario_id: str,
    object_term: str,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Query object sightings matching term/synonyms across type, label, make, model, color."""
    init_db(db_path)
    tokens = re.findall(r"[a-z0-9_]+", object_term.lower())
    if not tokens:
        return []

    clauses: List[str] = []
    params: List[Any] = [scenario_id]
    searchable = (
        "LOWER(o.type || ' ' || o.label || ' ' || o.color || ' ' || "
        "o.make || ' ' || o.model || ' ' || o.activity)"
    )

    for token in tokens:
        synonyms = _OBJECT_SYNONYMS.get(token, (token,))
        sub_clauses = [f"{searchable} LIKE ?" for _ in synonyms]
        clauses.append("(" + " OR ".join(sub_clauses) + ")")
        params.extend(f"%{syn}%" for syn in synonyms)

    where_sql = " AND ".join(clauses)
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                o.frame_id, o.scenario_id, f.timestamp, o.type, o.label,
                o.color, o.make, o.model, o.zone, o.activity, f.description
            FROM objects o
            JOIN frames f
              ON f.scenario_id = o.scenario_id AND f.frame_id = o.frame_id
            WHERE o.scenario_id = ? AND {where_sql}
            ORDER BY o.frame_id, o.id
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def query_by_zone(
    scenario_id: str,
    zone: str,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Return frames where telemetry zone OR any detected object's zone matches `zone`."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM frames f
            WHERE f.scenario_id = ?
              AND (
                  f.zone = ?
                  OR EXISTS (
                      SELECT 1 FROM objects o
                      WHERE o.scenario_id = f.scenario_id
                        AND o.frame_id = f.frame_id
                        AND o.zone = ?
                  )
              )
            ORDER BY f.frame_id
            """,
            (scenario_id, zone, zone),
        ).fetchall()
        return _attach_objects(conn, scenario_id, rows)


def search_text(
    scenario_id: str,
    query: str,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Full-text FTS5 search over frame descriptions and object labels."""
    init_db(db_path)
    tokens = re.findall(r"[a-zA-Z0-9_]+", query)
    if not tokens:
        return []
    fts_expr = " AND ".join(f"{tok}*" for tok in tokens)

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.*
            FROM frames_fts fts
            JOIN frames f
              ON f.scenario_id = fts.scenario_id AND f.frame_id = fts.frame_id
            WHERE fts.scenario_id = ? AND frames_fts MATCH ?
            ORDER BY f.frame_id
            """,
            (scenario_id, fts_expr),
        ).fetchall()
        return _attach_objects(conn, scenario_id, rows)


def list_objects(scenario_id: str, db_path: Path = config.DB_PATH) -> List[Dict[str, Any]]:
    """Return distinct detected objects with counts, zones, and first/last timestamps."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                o.type,
                o.label,
                o.color,
                o.make,
                o.model,
                COUNT(*) AS appearances,
                MIN(f.timestamp) AS first_seen,
                MAX(f.timestamp) AS last_seen,
                GROUP_CONCAT(DISTINCT o.zone) AS zones
            FROM objects o
            JOIN frames f
              ON f.scenario_id = o.scenario_id AND f.frame_id = o.frame_id
            WHERE o.scenario_id = ?
            GROUP BY o.type, o.label, o.color, o.make, o.model
            ORDER BY appearances DESC, o.label
            """,
            (scenario_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_alerts(
    scenario_id: str,
    min_severity: Optional[str] = None,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Return alerts for a scenario, optionally filtered to >= min_severity."""
    init_db(db_path)
    allowed: Optional[Tuple[str, ...]] = None
    if min_severity is not None:
        if min_severity not in config.SEVERITY_LEVELS:
            raise ValueError(f"Unknown severity '{min_severity}'.")
        min_idx = config.SEVERITY_LEVELS.index(min_severity)
        allowed = config.SEVERITY_LEVELS[min_idx:]

    with _connect(db_path) as conn:
        if allowed is None:
            rows = conn.execute(
                "SELECT * FROM alerts WHERE scenario_id = ? ORDER BY frame_id, id",
                (scenario_id,),
            ).fetchall()
        else:
            placeholders = ",".join("?" for _ in allowed)
            rows = conn.execute(
                f"""
                SELECT * FROM alerts
                WHERE scenario_id = ? AND severity IN ({placeholders})
                ORDER BY frame_id, id
                """,
                [scenario_id, *allowed],
            ).fetchall()
        return [dict(r) for r in rows]


def get_entity_timeline(
    scenario_id: str,
    label: str,
    db_path: Path = config.DB_PATH,
) -> List[Dict[str, Any]]:
    """Return chronological sightings for an entity label."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                o.frame_id, f.timestamp, o.type, o.label,
                o.zone, o.activity, f.description
            FROM objects o
            JOIN frames f
              ON f.scenario_id = o.scenario_id AND f.frame_id = o.frame_id
            WHERE o.scenario_id = ? AND o.label = ?
            ORDER BY o.frame_id, o.id
            """,
            (scenario_id, label),
        ).fetchall()
        return [dict(r) for r in rows]

"""OFFLINE script: extract 1-fps keyframes from a video, describe with Groq vision, and export scenario JSON.

Requires dev dependencies (`pip install -r requirements-dev.txt`) and `GROQ_API_KEY`.
Never imported or executed by the deployed Streamlit app.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

# Allow running as `python scripts/video_to_scenario.py` from drone-analyst/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.loader import load_scenario_dict


def _resize_width(frame: np.ndarray, target_width: int = 640) -> np.ndarray:
    """Resize BGR frame to target_width keeping aspect ratio."""
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def _mean_frame_diff(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Compute mean absolute pixel intensity difference [0..255] between two grayscale frames."""
    return float(np.mean(cv2.absdiff(prev_gray, curr_gray)))


def _describe_frame_with_groq(jpeg_bytes: bytes, zone_hint: str) -> Dict[str, Any]:
    """Call Groq vision on one JPEG frame with disk cache and strict JSON output."""
    digest = hashlib.sha256(jpeg_bytes).hexdigest()[:16]
    cache_path = config.CACHE_DIR / f"video_frame_{digest}.json"
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    api_key = config.get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY must be set to analyse real video frames.")

    prompt = (
        "Analyze this drone security frame and return STRICT JSON ONLY (no markdown fences) with keys:\n"
        '  "description": short one-sentence scene description,\n'
        '  "objects": list of objects each with keys '
        '{"type": "person"|"vehicle", "label": snake_case_id, '
        '"attributes": {"color": str, "make": str, "model": str, "clothing": str}, '
        f'"zone": one of {list(config.VALID_ZONES)} (default "{zone_hint}"), "activity": short verb}}.\n'
        "Return objects=[] if no person or vehicle is visible."
    )
    payload = {
        "model": config.GROQ_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}"},
                    },
                ],
            }
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        config.GROQ_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "drone-analyst/1.0",
        },
        method="POST",
    )
    time.sleep(config.LLM_SLEEP_SEC)
    with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_SEC) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    content = response["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    cache_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    return parsed


def convert_video_to_scenario(
    video_path: Path,
    scenario_id: str,
    title: str,
    output_path: Path,
    zone: str = "main_gate",
    start_hour: int = 12,
    diff_threshold: float = 3.0,
) -> Path:
    """Sample 1 fps frames, skip near-identical frames, describe via Groq vision, and write scenario JSON."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps)))

    frames_out: List[Dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    frame_idx = 0
    sim_minute = 0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            resized = _resize_width(bgr, target_width=640)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and _mean_frame_diff(prev_gray, gray) < diff_threshold:
                continue
            prev_gray = gray

            ok_enc, buf = cv2.imencode(".jpg", resized)
            if not ok_enc:
                continue

            vlm_data = _describe_frame_with_groq(buf.tobytes(), zone_hint=zone)
            hh = (start_hour + sim_minute // 60) % 24
            mm = sim_minute % 60
            ts = f"{hh:02d}:{mm:02d}"
            sim_minute += 1

            frames_out.append(
                {
                    "frame_id": len(frames_out) + 1,
                    "timestamp": ts,
                    "description": str(vlm_data.get("description", "Patrol frame.")),
                    "objects": vlm_data.get("objects", []),
                    "telemetry": {
                        "time": ts,
                        "zone": zone,
                        "lat": 18.5204,
                        "lon": 73.8567,
                        "altitude_m": 25.0,
                        "battery_pct": max(15.0, 95.0 - len(frames_out) * 1.5),
                        "dock_status": "airborne",
                    },
                }
            )
    finally:
        cap.release()

    payload = {
        "scenario_id": scenario_id,
        "title": title,
        "property": "Greenfield Estate",
        "date": "2026-03-14",
        "frames": frames_out,
    }
    load_scenario_dict(payload)  # validate against strict scenario schema
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    """CLI entrypoint for offline video-to-scenario extraction."""
    parser = argparse.ArgumentParser(description="Convert a 20-30s clip into a Drone Analyst scenario JSON.")
    parser.add_argument("video", type=Path, help="Input video file (.mp4)")
    parser.add_argument("--scenario-id", default="07_real_video_clip")
    parser.add_argument("--title", default="Real video clip patrol")
    parser.add_argument("--zone", default="main_gate", choices=list(config.VALID_ZONES))
    parser.add_argument("--start-hour", type=int, default=12)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out = args.output or (config.SCENARIOS_DIR / f"{args.scenario_id}.json")
    written = convert_video_to_scenario(
        video_path=args.video,
        scenario_id=args.scenario_id,
        title=args.title,
        output_path=out,
        zone=args.zone,
        start_hour=args.start_hour,
    )
    print(f"Wrote validated scenario to {written}")


if __name__ == "__main__":
    main()

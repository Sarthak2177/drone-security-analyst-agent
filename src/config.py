"""Central configuration for thresholds, zones, hours, paths, and LLM settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

# --- Paths ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
SCENARIOS_DIR: Path = DATA_DIR / "scenarios"
CACHE_DIR: Path = DATA_DIR / "cache"
DB_PATH: Path = DATA_DIR / "frames.db"

# --- Property Zones ---
VALID_ZONES: Tuple[str, ...] = (
    "main_gate",
    "driveway",
    "garage",
    "backyard",
    "perimeter_fence",
    "server_room",
    "fuel_store",
    "roof",
    "dock",
    "outer_perimeter",
)

RESTRICTED_ZONES: Tuple[str, ...] = (
    "server_room",
    "fuel_store",
    "roof",
)

HIGH_PRIORITY_ZONES: Tuple[str, ...] = (
    "main_gate",
    "perimeter_fence",
)

EXPECTED_PATROL_ROUTE: Tuple[str, ...] = (
    "dock",
    "main_gate",
    "driveway",
    "garage",
    "backyard",
    "perimeter_fence",
)

# --- Operating Hours (24h clock) ---
AFTER_HOURS_START: int = 22  # 22:00 inclusive
AFTER_HOURS_END: int = 5     # 05:00 exclusive

# --- Alert Thresholds ---
LOITER_MIN_FRAMES: int = 3
LOITER_ESCALATE_FRAMES: int = LOITER_MIN_FRAMES * 2
DELIVERY_MAX_FRAMES: int = 6
MAX_CONSECUTIVE_GAP_MINUTES: int = 2

GARMENTS: Tuple[str, ...] = (
    "hoodie",
    "jacket",
    "vest",
    "uniform",
    "coat",
    "shirt",
    "cap",
    "hat",
    "sweater",
    "suit",
    "jeans",
    "pants",
)

KNOWN_VEHICLES: Tuple[str, ...] = (
    "blue_ford_f150",
    "white_sprinter_van",
    "brown_delivery_van",
)

REPEAT_VISITS_INFO: int = 2
REPEAT_VISITS_ALERT: int = 3

BATTERY_LOW_PCT: float = 20.0
BATTERY_CRITICAL_PCT: float = 10.0

MIN_ALT_M: float = 5.0
MAX_ALT_M: float = 120.0

SEVERITY_LEVELS: Tuple[str, ...] = ("info", "low", "medium", "high", "critical")

# --- LLM Settings (Groq primary, Gemini optional, deterministic fallback) ---
GROQ_MODEL: str = "llama-3.3-70b-versatile"
GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_MODEL: str = "gemini-2.5-flash"
LLM_TIMEOUT_SEC: int = 15
LLM_SLEEP_SEC: float = 1.0


def _read_secret_or_env(name: str) -> Optional[str]:
    """Return a non-empty secret from os.environ or st.secrets, else None."""
    env_key = os.environ.get(name, "").strip()
    if env_key:
        return env_key

    try:
        import streamlit as st

        secret_key = str(st.secrets.get(name, "")).strip()
        return secret_key or None
    except Exception:
        return None


def get_groq_api_key() -> Optional[str]:
    """Return GROQ_API_KEY from environment or Streamlit secrets, else None."""
    return _read_secret_or_env("GROQ_API_KEY")


def get_gemini_api_key() -> Optional[str]:
    """Return GEMINI_API_KEY from environment or Streamlit secrets, else None."""
    return _read_secret_or_env("GEMINI_API_KEY")


def get_active_llm_provider() -> Optional[str]:
    """Return 'groq', 'gemini', or None when no API key is configured."""
    if get_groq_api_key():
        return "groq"
    if get_gemini_api_key():
        return "gemini"
    return None

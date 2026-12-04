"""Tests for src/agent.py and src/llm.py (deterministic fallback + caching)."""

from __future__ import annotations

from pathlib import Path

from src import config
from src.agent import answer_question, summarize_scenario
from src.experiment import compute_scaling_estimate, run_experiment
from src.llm import generate_text, read_cache, write_cache
from src.pipeline import run_scenario


def test_agent_answers_objects_question_without_llm(tmp_path: Path, monkeypatch) -> None:
    """Agent answers 'What objects were in the video?' with citations and no API key."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(config, "get_groq_api_key", lambda: None)

    db_path = tmp_path / "agent.db"
    run_scenario(config.SCENARIOS_DIR / "01_normal_day.json", db_path=db_path)

    resp = answer_question("01_normal_day", "What objects were in the video?", db_path=db_path, use_llm=False)
    assert resp["mode"] == "fallback"
    assert "Blue ford f150" in resp["answer"]
    assert "White sprinter van" in resp["answer"]
    assert "Person green vest" in resp["answer"]
    assert any("12:00" in c for c in resp["citations"])


def test_agent_answers_all_required_sample_questions(tmp_path: Path, monkeypatch) -> None:
    """Agent answers truck, blue truck, midnight alert, and battery questions grounded in index."""
    monkeypatch.setattr(config, "get_groq_api_key", lambda: None)
    db_path = tmp_path / "agent.db"

    res_01 = run_scenario(config.SCENARIOS_DIR / "01_normal_day.json", db_path=db_path)
    run_scenario(config.SCENARIOS_DIR / "02_midnight_loiterer.json", db_path=db_path)
    run_scenario(config.SCENARIOS_DIR / "03_low_battery_altitude.json", db_path=db_path)

    q_truck = answer_question("01_normal_day", "Show all truck events", db_path=db_path, use_llm=False)
    assert "08:15" in q_truck["answer"] and "12:00" in q_truck["answer"]

    q_blue = answer_question("01_normal_day", "When did the blue truck appear?", db_path=db_path, use_llm=False)
    assert "Frame #4 (08:15)" in q_blue["answer"]
    assert "Frame #15 (12:00)" in q_blue["answer"]

    q_mid = answer_question("02_midnight_loiterer", "Why was the midnight alert raised?", db_path=db_path, use_llm=False)
    assert "LOITERING" in q_mid["answer"]
    assert "00:03" in q_mid["answer"]

    q_bat_low = answer_question("03_low_battery_altitude", "Was the drone's battery ever low?", db_path=db_path, use_llm=False)
    assert "Yes" in q_bat_low["answer"] and "14:05" in q_bat_low["answer"]

    q_bat_ok = answer_question("01_normal_day", "Was the drone's battery ever low?", db_path=db_path, use_llm=False)
    assert "No" in q_bat_ok["answer"] and "52%" in q_bat_ok["answer"]

    q_unknown = answer_question("01_normal_day", "What is the stock price of AAPL?", db_path=db_path, use_llm=False)
    assert "can only answer" in q_unknown["answer"].lower()
    assert q_unknown["citations"] == []

    summary = summarize_scenario(
        "01_normal_day",
        res_01.scenario.title,
        len(res_01.frames),
        res_01.memory,
        res_01.alerts,
        use_llm=False,
    )
    assert "18 patrol frames" in summary["summary"]
    assert "2 visits" in summary["summary"]


def test_midnight_events_are_grounded(tmp_path: Path, monkeypatch) -> None:
    """Explicit midnight event questions route to LOITERING/after-hours alerts."""
    monkeypatch.setattr(config, "get_groq_api_key", lambda: None)
    db_path = tmp_path / "midnight.db"

    run_scenario(config.SCENARIOS_DIR / "01_normal_day.json", db_path=db_path)
    no_midnight = answer_question("01_normal_day", "Show all midnight events", db_path=db_path, use_llm=False)
    assert "No midnight" in no_midnight["answer"]
    assert no_midnight["tools_used"] == ["get_alerts"]

    run_scenario(config.SCENARIOS_DIR / "02_midnight_loiterer.json", db_path=db_path)
    midnight = answer_question("02_midnight_loiterer", "Show all midnight events", db_path=db_path, use_llm=False)
    assert "AFTER_HOURS_PRESENCE" in midnight["answer"]
    assert "LOITERING" in midnight["answer"]
    assert "Frame #2 (00:01)" in midnight["citations"]


def test_llm_disk_cache_hit_without_api_key(tmp_path: Path, monkeypatch) -> None:
    """Cached responses in CACHE_DIR are returned even when no API key is configured."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "get_groq_api_key", lambda: None)

    prompt = "Summarize test patrol."
    assert read_cache(prompt) is None
    write_cache(prompt, "Cached patrol summary.", source="test")
    assert generate_text(prompt) == "Cached patrol summary."


def test_experiment_stateful_beats_stateless() -> None:
    """Stateful pipeline achieves 100% precision and recall vs. stateless baseline and cuts VLM calls."""
    rows, summary = run_experiment()
    assert len(rows) == 6
    assert summary["stateful"]["precision"] == 1.0
    assert summary["stateful"]["recall"] == 1.0
    assert summary["stateless"]["precision"] < 1.0
    assert summary["stateless"]["recall"] < 1.0

    scaling = compute_scaling_estimate()
    assert scaling["frames_per_day_1fps"] == 86_400
    assert scaling["daily_reduction_pct"] > 50.0


def test_groq_tool_calling_and_fallback(tmp_path: Path, monkeypatch) -> None:
    """Groq provider executes tool calls against SQLite and falls back cleanly on API error."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "get_groq_api_key", lambda: "gsk_test_key")
    monkeypatch.setattr(config, "LLM_SLEEP_SEC", 0.0)

    db_path = tmp_path / "groq.db"
    run_scenario(config.SCENARIOS_DIR / "01_normal_day.json", db_path=db_path)

    calls = {"n": 0}

    def fake_post_groq(payload: dict, api_key: str) -> dict:
        assert api_key == "gsk_test_key"
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "tool_query_by_object",
                                        "arguments": '{"object_term": "truck"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Blue Ford F150 appeared at Frame #4 (08:15) and Frame #15 (12:00).",
                    }
                }
            ]
        }

    from src import llm

    monkeypatch.setattr(llm, "_post_groq", fake_post_groq)
    res = answer_question("01_normal_day", "Show all truck events", db_path=db_path, use_llm=True)
    assert res["mode"] == "groq"
    assert "query_by_object" in res["tools_used"]
    assert "Frame #15 (12:00)" in res["citations"]

    # Simulate Groq network/rate-limit failure -> seamless deterministic fallback
    def fail_post_groq(payload: dict, api_key: str) -> dict:
        raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(llm, "_post_groq", fail_post_groq)
    fallback_res = answer_question("01_normal_day", "What objects were in the video?", db_path=db_path, use_llm=True)
    assert fallback_res["mode"] == "fallback"
    assert "Blue ford f150" in fallback_res["answer"]

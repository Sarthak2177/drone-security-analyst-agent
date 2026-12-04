"""Streamlit dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src import config
from src.agent import answer_question, summarize_scenario
from src.experiment import compute_scaling_estimate, run_experiment
from src.index import (
    get_all_frames,
    get_events,
    query_by_object,
    query_by_time,
    query_by_zone,
    search_text,
)
from src.loader import list_scenarios, load_scenario
from src.pipeline import PipelineResult, run_all_scenarios, run_scenario

_SEVERITY_BADGE = {
    "critical": "CRITICAL",
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
    "info": "INFO",
}


@st.cache_resource
def _bootstrap_all_scenarios() -> Dict[str, PipelineResult]:
    """Index all scenarios at startup so SQLite FTS5 queries work immediately."""
    return run_all_scenarios(config.SCENARIOS_DIR, db_path=config.DB_PATH, use_llm=False)


def _render_alert_card(alert_dict: Dict[str, Any]) -> None:
    """Display a severity-coded alert card with recommended action."""
    sev = alert_dict["severity"].lower()
    badge = _SEVERITY_BADGE.get(sev, sev.upper())
    header = (
        f"**[{badge}] {alert_dict['rule']}** — "
        f"Frame #{alert_dict['frame_id']} ({alert_dict['timestamp']}) | "
        f"Zone: `{alert_dict['zone']}`"
    )
    body = f"{header}\n\n{alert_dict['message']}\n\n*Recommended action:* {alert_dict['recommended_action']}"
    if sev in ("critical", "high"):
        st.error(body)
    elif sev == "medium":
        st.warning(body)
    else:
        st.info(body)


def _render_sidebar(results: Dict[str, PipelineResult]) -> str:
    """Render sidebar scenario selector, LLM mode indicator, and thresholds."""
    st.sidebar.title("Drone Security Agent")
    st.sidebar.caption("FlytBase Prototype Dashboard")

    scenario_ids = sorted(results.keys())
    selected_id = st.sidebar.selectbox(
        "Select Patrol Scenario",
        options=scenario_ids,
        format_func=lambda sid: f"{sid} — {results[sid].scenario.title}",
    )

    if st.sidebar.button("Re-run Agent on Scenario", use_container_width=True):
        scenario_path = config.SCENARIOS_DIR / f"{selected_id}.json"
        if scenario_path.exists():
            results[selected_id] = run_scenario(load_scenario(scenario_path), db_path=config.DB_PATH)
            st.sidebar.success(f"Re-ran {selected_id}")

    provider = config.get_active_llm_provider()
    if provider == "groq":
        st.sidebar.success(f"LLM Mode: Groq ({config.GROQ_MODEL} + fallback)")
    else:
        st.sidebar.info("LLM Mode: Deterministic Fallback (no GROQ_API_KEY)")

    with st.sidebar.expander("Configured Thresholds", expanded=False):
        st.markdown(
            f"""
- **Loitering min frames:** `{config.LOITER_MIN_FRAMES}` (escalate at `{config.LOITER_ESCALATE_FRAMES}`)
- **Delivery grace max:** `{config.DELIVERY_MAX_FRAMES}` frames (daytime + known vehicle)
- **After-hours:** `{config.AFTER_HOURS_START:02d}:00 - {config.AFTER_HOURS_END:02d}:00`
- **Battery low / critical:** `< {config.BATTERY_LOW_PCT:.0f}%` / `< {config.BATTERY_CRITICAL_PCT:.0f}%`
- **Altitude envelope:** `{config.MIN_ALT_M:.0f}m - {config.MAX_ALT_M:.0f}m`
- **Restricted zones:** `{', '.join(config.RESTRICTED_ZONES)}`
- **Known vehicles:** `{', '.join(config.KNOWN_VEHICLES)}`
"""
        )

    st.sidebar.caption(f"Loaded {len(list_scenarios(config.SCENARIOS_DIR))} scenarios into SQLite FTS5.")
    return selected_id


def _render_header(selected_id: str, res: PipelineResult) -> None:
    """Render pinned one-sentence summary and KPI metric cards."""
    st.title("Drone Security Analyst Agent")
    st.caption(f"Property: **{res.scenario.property_name}** | Date: **{res.scenario.date}** | Scenario: `{selected_id}`")

    summary_info = summarize_scenario(
        scenario_id=selected_id,
        title=res.scenario.title,
        frame_count=len(res.frames),
        memory=res.memory,
        alerts=res.alerts,
        use_llm=bool(config.get_active_llm_provider()),
    )
    st.info(f"**Patrol Summary ({summary_info['mode']}):** {summary_info['summary']}")

    sev_counts: Dict[str, int] = {s: 0 for s in config.SEVERITY_LEVELS}
    for alert in res.alerts:
        sev_counts[alert.severity] = sev_counts.get(alert.severity, 0) + 1
    sev_summary = ", ".join(f"{k}:{v}" for k, v in sev_counts.items() if v > 0) or "none"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames Analysed", len(res.frames))
    c2.metric("Tracked Entities", res.memory.summary()["total_entities"])
    c3.metric("Alerts Raised", len(res.alerts), delta=sev_summary, delta_color="off")
    c4.metric("Min Battery", f"{res.min_battery_pct:.0f}%")


def _render_tab_logs_alerts(selected_id: str, res: PipelineResult) -> None:
    """Tab 1: Chronological event log, severity-filtered alerts, and entity memory."""
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        st.subheader("Chronological Event Log")
        events = get_events(selected_id, db_path=config.DB_PATH)
        if not events:
            st.info("No object sightings logged in this scenario (telemetry-only patrol).")
        else:
            event_df = pd.DataFrame(
                [
                    {
                        "Frame": ev["frame_id"],
                        "Time": ev["timestamp"],
                        "Zone": ev["zone"],
                        "Event": ev["text"],
                    }
                    for ev in events
                ]
            )
            st.dataframe(event_df, use_container_width=True, hide_index=True)

        st.subheader("Cross-Frame Entity Memory")
        entities = res.memory.summary()["entities"]
        if not entities:
            st.info("No entities tracked in memory for this scenario.")
        else:
            mem_df = pd.DataFrame(
                [
                    {
                        "Entity": e["label"],
                        "Type": e["type"],
                        "Visits": e["visits"],
                        "First": e["first_seen"],
                        "Last": e["last_seen"],
                        "Dwell by Zone": ", ".join(f"{z}:{c}" for z, c in e["total_dwell_by_zone"].items()),
                    }
                    for e in entities
                ]
            )
            st.dataframe(mem_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Security & Telemetry Alerts")
        sev_options = ["all", "critical", "high", "medium", "low", "info"]
        chosen_sev = st.selectbox("Filter by severity", options=sev_options, index=0)

        alert_dicts = [
            {
                "frame_id": a.frame_id,
                "timestamp": a.timestamp,
                "rule": a.rule,
                "severity": a.severity,
                "zone": a.zone,
                "message": a.message,
                "recommended_action": a.recommended_action,
            }
            for a in res.alerts
            if chosen_sev == "all" or a.severity == chosen_sev
        ]

        if not alert_dicts:
            st.success("No alerts matching the selected filter (clean patrol).")
        else:
            for item in alert_dicts:
                _render_alert_card(item)


def _render_tab_frame_index(selected_id: str) -> None:
    """Tab 2: Filterable frame-by-frame index and battery/altitude telemetry charts."""
    all_frames = get_all_frames(selected_id, db_path=config.DB_PATH)
    if not all_frames:
        st.warning("No indexed frames found.")
        return

    timestamps = [f["timestamp"] for f in all_frames]
    f1, f2, f3, f4 = st.columns(4)
    start_time = f1.selectbox("Start time", options=timestamps, index=0)
    end_time = f2.selectbox("End time", options=timestamps, index=len(timestamps) - 1)
    object_query = f3.text_input("Object filter (e.g. truck, person)", value="")
    zone_filter = f4.selectbox("Zone filter", options=["all", *config.VALID_ZONES], index=0)
    fts_query = st.text_input("Full-text description search (FTS5)", value="")

    # Apply time-range filter first
    frames = query_by_time(selected_id, start_time, end_time, db_path=config.DB_PATH)
    valid_ids = {f["frame_id"] for f in frames}

    if zone_filter != "all":
        zone_ids = {f["frame_id"] for f in query_by_zone(selected_id, zone_filter, db_path=config.DB_PATH)}
        valid_ids &= zone_ids

    if fts_query.strip():
        fts_ids = {f["frame_id"] for f in search_text(selected_id, fts_query.strip(), db_path=config.DB_PATH)}
        valid_ids &= fts_ids

    if object_query.strip():
        obj_matches = query_by_object(selected_id, object_query.strip(), db_path=config.DB_PATH)
        obj_ids = {r["frame_id"] for r in obj_matches}
        valid_ids &= obj_ids

    filtered = [f for f in frames if f["frame_id"] in valid_ids]

    st.caption(f"Showing {len(filtered)} of {len(all_frames)} indexed frames.")
    if not filtered:
        st.info("No frames match your current filter combination.")
    else:
        table_df = pd.DataFrame(
            [
                {
                    "Frame": f["frame_id"],
                    "Time": f["timestamp"],
                    "Drone Zone": f["zone"],
                    "Alt (m)": f["altitude_m"],
                    "Battery (%)": f["battery_pct"],
                    "Status": f["dock_status"],
                    "Objects": ", ".join(o["label"] for o in f["objects"]) or "-",
                    "Description": f["description"],
                }
                for f in filtered
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.subheader("Telemetry Trends")
    chart_df = pd.DataFrame(
        {
            "Timestamp": [f["timestamp"] for f in all_frames],
            "Battery (%)": [f["battery_pct"] for f in all_frames],
            "Altitude (m)": [f["altitude_m"] for f in all_frames],
        }
    ).set_index("Timestamp")
    c_bat, c_alt = st.columns(2)
    with c_bat:
        st.caption("Battery (%) over patrol")
        st.line_chart(chart_df[["Battery (%)"]])
    with c_alt:
        st.caption("Altitude (m) over patrol")
        st.line_chart(chart_df[["Altitude (m)"]])


def _render_tab_qa(selected_id: str) -> None:
    """Tab 3: Grounded Q&A chat with suggested question chips and citations."""
    st.subheader("Ask the Analyst Agent")
    st.caption("Answers are strictly grounded in SQLite index queries and cite Frame IDs + timestamps.")

    suggestions = [
        "What objects were in the video?",
        "Show all truck events",
        "When did the blue truck appear?",
        "Why was the midnight alert raised?",
        "Was the drone's battery ever low?",
    ]
    cols = st.columns(len(suggestions))
    clicked_question: str | None = None
    for idx, text in enumerate(suggestions):
        if cols[idx].button(text, key=f"chip_{selected_id}_{idx}", use_container_width=True):
            clicked_question = text

    history_key = f"qa_history_{selected_id}"
    if history_key not in st.session_state:
        st.session_state[history_key] = []

    typed_question = st.chat_input("Ask a question about this patrol (e.g. 'Show all truck events')...")
    active_question = clicked_question or typed_question

    if active_question:
        result = answer_question(
            scenario_id=selected_id,
            question=active_question,
            db_path=config.DB_PATH,
            use_llm=bool(config.get_active_llm_provider()),
        )
        st.session_state[history_key].append({"question": active_question, "result": result})

    if not st.session_state[history_key]:
        st.info("Click a suggested question above or type your own below.")
    else:
        for entry in reversed(st.session_state[history_key]):
            with st.chat_message("user"):
                st.write(entry["question"])
            with st.chat_message("assistant"):
                res_data = entry["result"]
                st.markdown(res_data["answer"])
                tools = ", ".join(res_data["tools_used"]) if res_data["tools_used"] else "none"
                cits = ", ".join(dict.fromkeys(res_data["citations"])) if res_data["citations"] else "none"
                st.caption(f"Mode: `{res_data['mode']}` | Index tools: `{tools}` | Citations: {cits}")
                if res_data.get("llm_error"):
                    st.caption(f"Groq diagnostic: {res_data['llm_error']}")


def _render_tab_experiment() -> None:
    """Tab 4: Stateless vs. Stateful benchmark table and edge-triage scaling math."""
    st.subheader("Experiment: Stateless Single-Frame vs. Stateful Temporal Agent")
    rows, summary = run_experiment()
    scaling = compute_scaling_estimate()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stateless Precision", f"{summary['stateless']['precision']:.1%}")
    m2.metric("Stateless Recall", f"{summary['stateless']['recall']:.1%}")
    m3.metric("Stateful Precision", f"{summary['stateful']['precision']:.1%}")
    m4.metric("Stateful Recall", f"{summary['stateful']['recall']:.1%}")

    exp_df = pd.DataFrame(rows)
    st.dataframe(exp_df, use_container_width=True, hide_index=True)

    st.subheader("Edge-Triage Scaling Estimate (1 fps Continuous Patrol)")
    s1, s2, s3 = st.columns(3)
    s1.metric("Raw 1 fps Frames / Day", f"{scaling['frames_per_day_1fps']:,}")
    s2.metric("VLM Calls / Day (Edge Triage)", f"{scaling['vlm_calls_per_day_edge_triage']:,}")
    s3.metric("VLM Call Reduction", f"{scaling['daily_reduction_pct']:.2f}%")
    st.caption(
        f"Across {scaling['sampled_total_frames']} sampled scenario frames, only "
        f"{scaling['sampled_state_transition_kept']} represent object/zone state transitions "
        f"({scaling['sampled_state_reduction_pct']}% sampled reduction), projecting to "
        f"{scaling['vlm_calls_per_day_edge_triage']:,} VLM calls/day vs {scaling['frames_per_day_1fps']:,} raw 1-fps frames."
    )


def main() -> None:
    """Render the complete Drone Security Analyst Agent dashboard."""
    st.set_page_config(
        page_title="Drone Security Analyst Agent",
        page_icon="🛡️",
        layout="wide",
    )

    results = _bootstrap_all_scenarios()
    if not results:
        st.error("No valid scenario files found in data/scenarios/.")
        return

    selected_id = _render_sidebar(results)
    res = results[selected_id]

    _render_header(selected_id, res)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Logs & Alerts", "Frame Index", "Ask the Agent", "Why this design"]
    )
    with tab1:
        _render_tab_logs_alerts(selected_id, res)
    with tab2:
        _render_tab_frame_index(selected_id)
    with tab3:
        _render_tab_qa(selected_id)
    with tab4:
        _render_tab_experiment()


if __name__ == "__main__":
    main()

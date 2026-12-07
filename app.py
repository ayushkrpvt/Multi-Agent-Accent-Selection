"""
Streamlit UI for the Multi-Agent Accent Analysis System.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import pandas as pd
import streamlit as st

from config.settings import (
    OLLAMA_MODEL_NAME,
    accent_display_name,
    configure_logging,
    create_project_directories,
)
from graph.workflow import AGENT_STEPS, stream_workflow
from tools.pdf_report import create_pdf_report
from tools.session_store import (
    delete_all_sessions,
    list_sessions,
    load_session,
    save_session,
)

configure_logging()
create_project_directories()

st.set_page_config(page_title="Accent Analysis System", page_icon="🎙️", layout="wide")

STATUS_ICON = {
    "success": "✅", "completed": "✅", "failed": "❌", "skipped": "⏭️",
    "no_speech": "🔇", "stopped": "⏹️", "running": "🔄",
}

AGENT_LABELS = {agent: label for _, agent, label in AGENT_STEPS}
NODE_TO_AGENT = {node: agent for node, agent, _ in AGENT_STEPS}

if "workflow_state" not in st.session_state:
    st.session_state.workflow_state = None


# =============================================================================
# Sidebar: configuration + recent sessions
# =============================================================================

with st.sidebar:
    st.header("🎙️ Accent Analysis")
    st.caption(
        f"**LLM (Agents 3, 5, 6):** Ollama · `{OLLAMA_MODEL_NAME}`  \n"
        "**Speech-to-text:** Faster-Whisper (local)  \n"
        "**Accent model:** SpeechBrain ECAPA (local)"
    )
    st.divider()
    st.subheader("🕘 Recent sessions")

    sessions = list_sessions()
    if not sessions:
        st.caption("No sessions yet. Completed analyses appear here.")
    for session in sessions:
        current = (st.session_state.workflow_state or {}).get("run_id") == session["run_id"]
        mark = "✅" if session["approved"] else ("⚠️" if session["accent"] else "❌")
        label = f"{mark} {str(session['title'])[:38]}"
        if st.button(label, key=f"session_{session['run_id']}", width="stretch",
                     type="primary" if current else "secondary"):
            loaded = load_session(session["run_id"])
            if loaded:
                st.session_state.workflow_state = loaded
                st.rerun()
        st.caption(
            f"{session['accent'] or 'No result'} · {session['when']}  \n"
            f"[{str(session['url'] or '')[:45]}]({session['url']})"
        )

    if sessions:
        st.divider()
        if st.button("🗑️ Clear history", width="stretch"):
            delete_all_sessions()
            st.session_state.workflow_state = None
            st.rerun()


# =============================================================================
# Input
# =============================================================================

st.title("🎙️ Multi-Agent Accent Analysis System")
st.caption(
    "Paste a public YouTube URL. Six agents download the audio, transcribe it, analyse the "
    "language, classify the accent, validate the result and write a report."
)

col_url, col_btn = st.columns([5, 1])
with col_url:
    video_url = st.text_input(
        "Public video URL", placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with col_btn:
    run_button = st.button("▶ Analyze", type="primary", width="stretch",
                           disabled=not video_url.strip())


# =============================================================================
# Live run with agent trace
# =============================================================================

def run_with_live_trace(url: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {}
    started = time.perf_counter()

    with st.status("Agents are working…", expanded=True) as status_box:
        rows = {}
        for index, (node, agent, label) in enumerate(AGENT_STEPS):
            rows[agent] = st.empty()
            rows[agent].markdown(
                f"🔄 **{label}** — running…" if index == 0 else f"⏳ {label} — waiting"
            )
        progress = st.progress(0.0, text="Starting…")

        try:
            for node, update, state in stream_workflow(url):
                agent = NODE_TO_AGENT.get(node, node)
                node_entry = next(
                    (e for e in reversed(update.get("trace") or []) if e.get("node_result")), {}
                )
                status = node_entry.get("status", "completed")
                icon = STATUS_ICON.get(status, "•")
                detail = node_entry.get("summary") or node_entry.get("message", "")
                rows[agent].markdown(
                    f"{icon} **{AGENT_LABELS.get(agent, agent)}** — {detail} "
                    f"<span style='color:gray'>({node_entry.get('duration_seconds', 0):.1f}s)</span>",
                    unsafe_allow_html=True,
                )

                done = [a for _, a, _ in AGENT_STEPS].index(agent) + 1
                progress.progress(done / len(AGENT_STEPS), text=f"{done}/{len(AGENT_STEPS)} agents finished")
                if done < len(AGENT_STEPS) and state.get("workflow_status") == "running":
                    next_agent = AGENT_STEPS[done][1]
                    rows[next_agent].markdown(f"🔄 **{AGENT_LABELS[next_agent]}** — running…")

        except Exception as exc:  # unexpected crash outside the agents
            status_box.update(label="Workflow crashed", state="error")
            st.exception(exc)
            return state

        if state.get("workflow_status") == "running":
            state["workflow_status"] = "stopped"

        # Mark agents that never ran.
        ran = {e.get("agent") for e in state.get("trace", []) if e.get("node_result")}
        for _, agent, label in AGENT_STEPS:
            if agent not in ran:
                rows[agent].markdown(f"⏭️ {label} — not run")

        elapsed = time.perf_counter() - started
        final = state.get("workflow_status")
        if final == "completed":
            status_box.update(label=f"Analysis complete in {elapsed:.0f}s", state="complete", expanded=False)
        else:
            status_box.update(label=f"Workflow {final}: {state.get('workflow_error') or ''}"[:120],
                              state="error", expanded=True)

    save_session(state)
    return state


if run_button and video_url.strip():
    st.session_state.workflow_state = run_with_live_trace(video_url.strip())

state = st.session_state.workflow_state

if not state:
    st.info("Enter a URL and press **Analyze**, or open a recent session from the sidebar.")
    st.stop()


# =============================================================================
# Results
# =============================================================================

workflow_status = state.get("workflow_status")
if workflow_status != "completed":
    st.error(f"Workflow {workflow_status}: {state.get('workflow_error') or 'see the Agent Trace tab.'}")

validation = state.get("validation_result") or {}
accent = state.get("accent_classification") or {}

st.markdown(f"#### {state.get('video_title') or state.get('video_url')}")
st.caption(f"{state.get('original_url') or state.get('video_url')} · run `{state.get('run_id')}`")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted accent", accent.get("predicted_accent_display") or accent_display_name(state.get("predicted_accent")))
refined = validation.get("refined_confidence")
m2.metric(
    "Confidence (refined)",
    f"{refined:.0%}" if refined is not None else (f"{accent['confidence']:.0%}" if accent.get("confidence") is not None else "N/A"),
    delta=(f"{refined - validation['original_confidence']:+.0%} after validation"
           if refined is not None and validation.get("original_confidence") is not None else None),
)
m3.metric("Validation", "✅ Approved" if state.get("final_result_approved") else "⚠️ Not approved")
m4.metric("Evidence strength", str(state.get("evidence_strength") or "N/A").title())

report_tab, trace_tab, raw_tab = st.tabs(["📄 Final Report", "🔍 Agent Trace", "🧩 Raw Outputs"])


# ---------------- Final report ----------------
with report_tab:
    report_md = state.get("final_report") or ""
    report_data = state.get("report_data") or {}

    if report_md:
        c1, c2, _ = st.columns([1, 1, 3])
        if report_data:
            c1.download_button(
                "📄 Download PDF", data=create_pdf_report(report_data),
                file_name=f"accent_report_{state.get('run_id')}.pdf", mime="application/pdf",
                type="primary", width="stretch",
            )
        c2.download_button(
            "⬇️ Markdown", data=report_md, file_name=f"accent_report_{state.get('run_id')}.md",
            mime="text/markdown", width="stretch",
        )
        st.markdown(report_md.replace("# Accent Analysis Report", "", 1))
    else:
        st.warning("No report was generated. Check the Agent Trace tab for the agent that stopped.")


# ---------------- Agent trace ----------------
with trace_tab:
    node_entries = [e for e in state.get("trace", []) if e.get("node_result")]
    if node_entries:
        st.subheader("Agent timeline")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Agent": AGENT_LABELS.get(e["agent"], e["agent"]),
                        "Status": f"{STATUS_ICON.get(e['status'], '')} {e['status']}",
                        "Result": e.get("summary") or e.get("message"),
                        "Time (s)": e.get("duration_seconds"),
                        "Finished (UTC)": str(e.get("timestamp", ""))[11:19],
                    }
                    for e in node_entries
                ]
            ),
            hide_index=True, width="stretch",
        )
        total = sum(e.get("duration_seconds") or 0 for e in node_entries)
        st.caption(f"Total agent time: {total:.1f}s")

    with st.expander("Detailed event log (including internal steps)"):
        for e in state.get("trace", []):
            icon = STATUS_ICON.get(e.get("status"), "•")
            st.markdown(
                f"{icon} `{str(e.get('timestamp', ''))[11:19]}` **{e.get('agent')}** — {e.get('message')}"
            )

    if state.get("errors"):
        st.subheader("Errors")
        for err in state["errors"]:
            st.error(err)


# ---------------- Raw outputs ----------------
with raw_tab:
    outputs = state.get("agent_outputs") or {}
    st.caption("Exactly what each agent returned to the workflow.")

    for _, agent, label in AGENT_STEPS:
        output = outputs.get(agent)
        with st.expander(f"{label}" + ("" if output is not None else " — not run")):
            if output is None:
                st.info("This agent did not run.")
                continue
            if agent == "speech_to_text_agent":
                st.text_area("Transcript", output.get("transcript", ""), height=140)
            if agent == "reporting_agent":
                output = {k: v for k, v in output.items() if k != "final_report"}
            st.json(output, expanded=1)
            st.download_button(
                "⬇️ JSON", data=json.dumps(output, indent=2, default=str, ensure_ascii=False),
                file_name=f"{agent}_{state.get('run_id')}.json", mime="application/json",
                key=f"dl_{agent}",
            )

    with st.expander("Complete workflow state"):
        st.download_button(
            "⬇️ Full state JSON", data=json.dumps(state, indent=2, default=str, ensure_ascii=False),
            file_name=f"workflow_state_{state.get('run_id')}.json", mime="application/json",
        )
        st.json(state, expanded=False)

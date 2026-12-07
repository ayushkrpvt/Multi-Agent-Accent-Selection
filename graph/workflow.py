from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from langgraph.graph import END, START, StateGraph

from agents.accent_classification_agent import accent_classification_agent
from agents.linguistic_analysis_agent import linguistic_analysis_agent
from agents.reporting_agent import reporting_agent
from agents.speech_to_text_agent import speech_to_text_agent
from agents.validation_agent import validation_agent
from agents.video_processing_agent import video_processing_agent
from graph.state import WorkflowState

# Node name -> (agent name, readable label). Order = execution order.
AGENT_STEPS: List[Tuple[str, str, str]] = [
    ("video_processing", "video_processing_agent", "Agent 1 · Video Processing"),
    ("speech_to_text", "speech_to_text_agent", "Agent 2 · Speech-to-Text"),
    ("linguistic_analysis", "linguistic_analysis_agent", "Agent 3 · Linguistic Analysis"),
    ("accent_classification", "accent_classification_agent", "Agent 4 · Accent Classification"),
    ("validation", "validation_agent", "Agent 5 · Validation"),
    ("reporting", "reporting_agent", "Agent 6 · Reporting"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# Shared helpers
# =============================================================================

def _append_error(state: WorkflowState, error: Optional[str]) -> List[str]:
    errors = list(state.get("errors", []))
    if error and error not in errors:
        errors.append(error)
    return errors


def _merge_trace(
    state: WorkflowState,
    update: Dict[str, Any],
    agent: str,
    status: str,
    message: str,
    duration: float,
    summary: str = "",
) -> List[Dict[str, Any]]:
    """Keep existing trace entries, add the agent's own entries and one node entry."""

    trace = list(state.get("trace", []))

    for entry in update.get("trace", []) or []:
        if isinstance(entry, dict) and entry not in trace:
            trace.append(entry)

    trace.append(
        {
            "agent": agent,
            "status": status,
            "message": message,
            "summary": summary,
            "duration_seconds": round(duration, 2),
            "timestamp": _now(),
            "node_result": True,
        }
    )
    return trace


def _record_output(state: WorkflowState, agent: str, update: Dict[str, Any]) -> Dict[str, Any]:
    outputs = dict(state.get("agent_outputs", {}))
    outputs[agent] = {k: v for k, v in update.items() if k != "trace"}
    return outputs


def _finish(
    state: WorkflowState,
    update: Dict[str, Any],
    *,
    agent: str,
    status: str,
    error: Optional[str],
    workflow_status: str,
    started: float,
    success_message: str,
    summary: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    duration = time.perf_counter() - started
    result: Dict[str, Any] = {
        **update,
        **(extra or {}),
        "current_agent": agent,
        "workflow_status": workflow_status,
        "workflow_error": error if workflow_status in ("failed", "stopped") else None,
        "errors": _append_error(state, error),
        "agent_outputs": _record_output(state, agent, update),
    }
    result["trace"] = _merge_trace(
        state, update, agent, status, error or success_message, duration, summary
    )
    return result


# =============================================================================
# Agent 1 wrapper (unchanged mapping logic)
# =============================================================================

def _run_video_processing(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = video_processing_agent(dict(state))

    video_result = update.get("video_processing", {})
    if not isinstance(video_result, dict):
        video_result = {}

    status = update.get("video_processing_status") or video_result.get("status") or "failed"
    error = update.get("video_processing_error") or video_result.get("error_message")

    def pick(state_key: str, result_key: str):
        value = update.get(state_key)
        return value if value is not None else video_result.get(result_key)

    extra = {
        "video_processing_status": status,
        "video_processing_error": error,
        "source_type": update.get("source_type") or video_result.get("source_type"),
        "original_url": update.get("original_url")
        or video_result.get("original_url")
        or state.get("video_url"),
        "video_title": update.get("video_title") or video_result.get("title"),
        "video_uploader": update.get("video_uploader") or video_result.get("uploader"),
        "media_path": update.get("media_path") or video_result.get("media_path"),
        "audio_path": update.get("audio_path") or video_result.get("audio_path"),
        "audio_duration_seconds": pick("audio_duration_seconds", "duration_seconds"),
        "audio_sample_rate": pick("audio_sample_rate", "sample_rate"),
        "audio_channels": pick("audio_channels", "channels"),
        "audio_file_size_bytes": pick("audio_file_size_bytes", "file_size_bytes"),
    }

    ok = status == "success"
    summary = (
        f"\"{extra['video_title']}\" · {extra['audio_duration_seconds'] or 0:.0f}s audio"
        if ok
        else ""
    )

    # Agent 1 returns its own "errors" list; merge it with the state's.
    update = {k: v for k, v in update.items() if k != "errors"}

    return _finish(
        state, update, agent="video_processing_agent", status=status, error=error,
        workflow_status="running" if ok else "failed", started=started,
        success_message="Video processing completed successfully.",
        summary=summary, extra=extra,
    )


# =============================================================================
# Agent 2 wrapper
# =============================================================================

def _run_speech_to_text(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = speech_to_text_agent(dict(state))

    status = update.get("speech_to_text_status", "failed")
    error = update.get("speech_to_text_error")
    transcript = str(update.get("transcript") or "").strip()
    speech_detected = bool(update.get("speech_detected", bool(transcript)))

    if status == "completed" and speech_detected and transcript:
        workflow_status, error_out = "running", None
    elif status == "no_speech":
        workflow_status, error_out = "stopped", error or "No reliable speech was detected."
    else:
        workflow_status, error_out = "failed", error or "Speech-to-text processing failed."

    summary = (
        f"{len(transcript.split())} words · language {update.get('detected_language')}"
        if transcript
        else ""
    )

    return _finish(
        state, update, agent="speech_to_text_agent", status=status, error=error_out,
        workflow_status=workflow_status, started=started,
        success_message="Speech-to-text processing completed successfully.",
        summary=summary, extra={"speech_detected": speech_detected},
    )


# =============================================================================
# Agent 3 wrapper
# =============================================================================

def _run_linguistic_analysis(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = linguistic_analysis_agent(dict(state))

    status = update.get("linguistic_analysis_status", "failed")
    error = update.get("linguistic_analysis_error")
    result = update.get("linguistic_analysis") or {}

    # Agent 3 is supporting evidence: if it is skipped or fails, the
    # workflow continues with audio-only classification.
    summary = ""
    if status == "completed":
        features = sum(
            len(result.get(k, []))
            for k in ("regional_phrases", "idioms", "discourse_features", "accent_indicators")
        ) + len((result.get("vocabulary_analysis") or {}).get("features", [])) + len(
            (result.get("grammar_analysis") or {}).get("features", [])
        )
        signals = result.get("variety_signals") or {}
        top = next(iter(signals.items()), None)
        summary = f"{features} features" + (f" · clues point to {top[0]}" if top else " · no regional clues")
        if result.get("llm_attempt_status") == "failed":
            summary += " · LLM failed, lexicon only"

    return _finish(
        state, update, agent="linguistic_analysis_agent", status=status, error=error,
        workflow_status="running", started=started,
        success_message="Linguistic analysis completed successfully.",
        summary=summary,
    )


# =============================================================================
# Agent 4 wrapper
# =============================================================================

def _run_accent_classification(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = accent_classification_agent(dict(state))

    status = update.get("accent_classification_status", "failed")
    error = update.get("accent_classification_error")
    result = update.get("accent_classification") or {}

    summary = ""
    if status == "completed":
        summary = (
            f"{result.get('predicted_accent_display')} · confidence "
            f"{(result.get('confidence') or 0):.0%} ({result.get('confidence_level')})"
        )

    return _finish(
        state, update, agent="accent_classification_agent", status=status,
        error=error or (None if status == "completed" else "Accent classification failed."),
        workflow_status="running" if status == "completed" else "failed",
        started=started,
        success_message="Accent classification completed successfully.",
        summary=summary,
    )


# =============================================================================
# Agent 5 wrapper
# =============================================================================

def _run_validation(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = validation_agent(dict(state))

    status = update.get("validation_status", "failed")
    error = update.get("validation_error")
    result = update.get("validation_result") or {}

    summary = ""
    if status == "completed":
        summary = (
            f"{'Approved' if result.get('approved') else 'Not approved'} · "
            f"{result.get('evidence_strength')} evidence · confidence "
            f"{(result.get('original_confidence') or 0):.0%} → {(result.get('refined_confidence') or 0):.0%}"
        )

    return _finish(
        state, update, agent="validation_agent", status=status, error=error,
        workflow_status="running" if status == "completed" else "failed",
        started=started,
        success_message="Validation completed successfully.",
        summary=summary,
        extra={
            "final_result_approved": result.get("approved"),
            "confidence_adjustment": result.get("confidence_adjustment"),
            "evidence_strength": result.get("evidence_strength"),
        },
    )


# =============================================================================
# Agent 6 wrapper
# =============================================================================

def _run_reporting(state: WorkflowState) -> Dict[str, Any]:
    started = time.perf_counter()
    update = reporting_agent(dict(state))

    status = update.get("reporting_status", "failed")
    error = update.get("reporting_error")
    narrative = (update.get("report_data") or {}).get("narrative") or {}

    summary = ""
    if status == "completed":
        source = str(narrative.get("source", ""))
        summary = "Report generated" + (" (template text)" if source.startswith("template") else "")

    return _finish(
        state, update, agent="reporting_agent", status=status, error=error,
        workflow_status="completed" if status == "completed" else "failed",
        started=started,
        success_message="Final report generated successfully.",
        summary=summary,
        extra={"finished_at": _now()},
    )


# =============================================================================
# Routing
# =============================================================================

def _route_after_video(state: WorkflowState) -> str:
    if state.get("video_processing_status") == "success" and state.get("audio_path"):
        return "continue"
    return "stop"


def _route_after_speech_to_text(state: WorkflowState) -> str:
    transcript = str(state.get("transcript") or "").strip()
    if (
        state.get("speech_to_text_status") == "completed"
        and state.get("speech_detected") is True
        and transcript
    ):
        return "continue"
    return "stop"


def _route_after_accent(state: WorkflowState) -> str:
    return "continue" if state.get("accent_classification_status") == "completed" else "stop"


def _route_after_validation(state: WorkflowState) -> str:
    return "continue" if state.get("validation_status") == "completed" else "stop"


# =============================================================================
# Workflow construction
# =============================================================================

def build_workflow():
    """
    START → video_processing → speech_to_text → linguistic_analysis
          → accent_classification → validation → reporting → END

    Stops early when there is no audio, no speech, no classification or
    validation fails. Linguistic analysis never stops the workflow (it is
    supporting evidence).
    """

    graph = StateGraph(WorkflowState)

    graph.add_node("video_processing", _run_video_processing)
    graph.add_node("speech_to_text", _run_speech_to_text)
    graph.add_node("linguistic_analysis", _run_linguistic_analysis)
    graph.add_node("accent_classification", _run_accent_classification)
    graph.add_node("validation", _run_validation)
    graph.add_node("reporting", _run_reporting)

    graph.add_edge(START, "video_processing")
    graph.add_conditional_edges(
        "video_processing", _route_after_video,
        {"continue": "speech_to_text", "stop": END},
    )
    graph.add_conditional_edges(
        "speech_to_text", _route_after_speech_to_text,
        {"continue": "linguistic_analysis", "stop": END},
    )
    graph.add_edge("linguistic_analysis", "accent_classification")
    graph.add_conditional_edges(
        "accent_classification", _route_after_accent,
        {"continue": "validation", "stop": END},
    )
    graph.add_conditional_edges(
        "validation", _route_after_validation,
        {"continue": "reporting", "stop": END},
    )
    graph.add_edge("reporting", END)

    return graph.compile()


workflow = build_workflow()


# =============================================================================
# Public runners
# =============================================================================

def _initial_state(video_url: str, run_id: Optional[str]) -> WorkflowState:
    state: WorkflowState = {
        "video_url": video_url,
        "workflow_status": "running",
        "workflow_error": None,
        "errors": [],
        "trace": [],
        "agent_outputs": {},
        "started_at": _now(),
    }
    if run_id:
        state["run_id"] = run_id
    return state


def stream_workflow(
    video_url: str,
    run_id: Optional[str] = None,
) -> Iterator[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """
    Run the workflow and yield (node_name, node_update, full_state_so_far)
    after each agent finishes. Used by the Streamlit live trace.
    """

    state: Dict[str, Any] = dict(_initial_state(video_url, run_id))

    for chunk in workflow.stream(state, stream_mode="updates"):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            state.update(update)
            yield node, update, state


def run_workflow(
    video_url: str,
    run_id: Optional[str] = None,
    on_step: Optional[Callable[[str, Dict[str, Any], Dict[str, Any]], None]] = None,
) -> WorkflowState:
    """Run all six agents for a public video URL and return the final state."""

    state: Dict[str, Any] = {}
    for node, update, state in stream_workflow(video_url, run_id):
        if on_step:
            on_step(node, update, state)

    if state.get("workflow_status") == "running":
        # Stopped early by a routing decision without an explicit failure.
        state["workflow_status"] = "stopped"

    state.setdefault("finished_at", _now())
    return state  # type: ignore[return-value]

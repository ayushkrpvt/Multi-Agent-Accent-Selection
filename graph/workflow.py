from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from agents.linguistic_analysis_agent import (
    linguistic_analysis_agent,
)
from agents.accent_classification_agent import (
    accent_classification_agent,
)
from agents.speech_to_text_agent import (
    speech_to_text_agent,
)
from agents.video_processing_agent import (
    video_processing_agent,
)
from agents.accent_classification_agent import (
    accent_classification_agent,
)
from agents.validation_agent import (
    validation_agent,
)
from agents.reporting_agent import (
    reporting_agent,
)
from graph.state import WorkflowState


# =============================================================================
# Shared workflow helpers
# =============================================================================

def _trace_entry(
    agent: str,
    status: str,
    message: str,
) -> Dict[str, str]:
    """
    Create one workflow trace entry.
    """

    return {
        "agent": agent,
        "status": status,
        "message": message,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }


def _append_error(
    state: WorkflowState,
    error: Optional[str],
) -> List[str]:
    """
    Append an error without adding duplicate messages.
    """

    errors = list(
        state.get("errors", [])
    )

    if error and error not in errors:
        errors.append(error)

    return errors


def _merge_trace(
    state: WorkflowState,
    update: Dict[str, Any],
    agent: str,
    status: str,
    message: str,
) -> List[Dict[str, Any]]:
    """
    Preserve existing trace entries and append one node-level event.

    If an agent already returned trace entries, those entries are also
    retained without duplicating entries already present in state.
    """

    existing_trace = list(
        state.get("trace", [])
    )

    returned_trace = update.get(
        "trace",
        [],
    )

    if isinstance(returned_trace, list):
        for entry in returned_trace:
            if (
                isinstance(entry, dict)
                and entry not in existing_trace
            ):
                existing_trace.append(entry)

    node_entry = _trace_entry(
        agent=agent,
        status=status,
        message=message,
    )

    existing_trace.append(node_entry)

    return existing_trace


# =============================================================================
# Agent 1 wrapper
# =============================================================================

def _run_video_processing(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 1 and map its result into WorkflowState.
    """

    update = video_processing_agent(
        dict(state)
    )

    video_result = update.get(
        "video_processing",
        {},
    )

    if not isinstance(video_result, dict):
        video_result = {}

    status = (
        update.get("video_processing_status")
        or video_result.get("status")
        or "failed"
    )

    error = (
        update.get("video_processing_error")
        or video_result.get("error_message")
    )

    audio_path = (
        update.get("audio_path")
        or video_result.get("audio_path")
    )

    media_path = (
        update.get("media_path")
        or video_result.get("media_path")
    )

    workflow_update: Dict[str, Any] = {
        **update,

        "video_processing_status": status,
        "video_processing_error": error,

        "source_type": (
            update.get("source_type")
            or video_result.get("source_type")
        ),

        "original_url": (
            update.get("original_url")
            or video_result.get("original_url")
            or state.get("video_url")
        ),

        "video_title": (
            update.get("video_title")
            or video_result.get("title")
        ),

        "video_uploader": (
            update.get("video_uploader")
            or video_result.get("uploader")
        ),

        "media_path": media_path,
        "audio_path": audio_path,

        "audio_duration_seconds": (
            update.get("audio_duration_seconds")
            if update.get(
                "audio_duration_seconds"
            ) is not None
            else video_result.get(
                "duration_seconds"
            )
        ),

        "audio_sample_rate": (
            update.get("audio_sample_rate")
            if update.get(
                "audio_sample_rate"
            ) is not None
            else video_result.get("sample_rate")
        ),

        "audio_channels": (
            update.get("audio_channels")
            if update.get(
                "audio_channels"
            ) is not None
            else video_result.get("channels")
        ),

        "audio_file_size_bytes": (
            update.get(
                "audio_file_size_bytes"
            )
            if update.get(
                "audio_file_size_bytes"
            ) is not None
            else video_result.get(
                "file_size_bytes"
            )
        ),

        "current_agent": (
            "video_processing_agent"
        ),

        "workflow_status": (
            "running"
            if status == "success"
            else "failed"
        ),

        "workflow_error": (
            None
            if status == "success"
            else error
        ),
    }

    if error:
        workflow_update["errors"] = (
            _append_error(
                state=state,
                error=error,
            )
        )
    else:
        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = _merge_trace(
        state=state,
        update=update,
        agent="video_processing_agent",
        status=status,
        message=(
            error
            or (
                "Video processing completed "
                "successfully."
            )
        ),
    )

    return workflow_update


# =============================================================================
# Agent 2 wrapper
# =============================================================================

def _run_speech_to_text(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 2 using Agent 1's audio_path.
    """

    update = speech_to_text_agent(
        dict(state)
    )

    status = update.get(
        "speech_to_text_status",
        "failed",
    )

    error = update.get(
        "speech_to_text_error"
    )

    transcript = str(
        update.get("transcript") or ""
    ).strip()

    # Preserve Agent 2's own validation result.
    speech_detected = bool(
        update.get(
            "speech_detected",
            bool(transcript),
        )
    )

    successful = (
        status == "completed"
        and speech_detected
        and bool(transcript)
    )

    if successful:
        workflow_status = "running"
        workflow_error = None

    elif status == "no_speech":
        workflow_status = "stopped"
        workflow_error = (
            error
            or "No reliable speech was detected."
        )

    else:
        workflow_status = "failed"
        workflow_error = (
            error
            or "Speech-to-text processing failed."
        )

    workflow_update: Dict[str, Any] = {
        **update,

        "speech_detected": speech_detected,

        "current_agent": (
            "speech_to_text_agent"
        ),

        "workflow_status": workflow_status,

        "workflow_error": workflow_error,
    }

    if workflow_error:
        workflow_update["errors"] = (
            _append_error(
                state=state,
                error=workflow_error,
            )
        )
    else:
        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = _merge_trace(
        state=state,
        update=update,
        agent="speech_to_text_agent",
        status=status,
        message=(
            workflow_error
            or (
                "Speech-to-text processing "
                "completed successfully."
            )
        ),
    )

    return workflow_update


# =============================================================================
# Agent 3 wrapper
# =============================================================================

def _run_linguistic_analysis(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 3 using Agent 2's validated transcript.
    """

    update = linguistic_analysis_agent(
        dict(state)
    )

    status = update.get(
        "linguistic_analysis_status",
        "failed",
    )

    error = update.get(
        "linguistic_analysis_error"
    )

    linguistic_result = update.get(
        "linguistic_analysis",
        {},
    )

    if not isinstance(
        linguistic_result,
        dict,
    ):
        linguistic_result = {}

    if status == "completed":
        workflow_status = "completed"
        workflow_error = None

    elif status == "skipped":
        workflow_status = "stopped"
        workflow_error = (
            error
            or "Linguistic analysis was skipped."
        )

    else:
        workflow_status = "failed"
        workflow_error = (
            error
            or "Linguistic analysis failed."
        )

    workflow_update: Dict[str, Any] = {
        **update,

        "linguistic_model_provider": (
            linguistic_result.get(
                "model_provider"
            )
        ),

        "linguistic_model_name": (
            linguistic_result.get(
                "model_name"
            )
        ),

        "current_agent": (
            "linguistic_analysis_agent"
        ),

        "workflow_status": workflow_status,

        "workflow_error": workflow_error,
    }

    if workflow_error:
        workflow_update["errors"] = (
            _append_error(
                state=state,
                error=workflow_error,
            )
        )
    else:
        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = _merge_trace(
        state=state,
        update=update,
        agent="linguistic_analysis_agent",
        status=status,
        message=(
            workflow_error
            or (
                "Linguistic analysis completed "
                "successfully."
            )
        ),
    )

    return workflow_update


# =============================================================================
# Agent 4 wrapper
# =============================================================================

def _run_accent_classification(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 4 using Agent 1's audio and Agent 2/3 context.
    """

    update = accent_classification_agent(
        dict(state)
    )

    status = update.get(
        "accent_classification_status",
        "failed",
    )
    error = update.get(
        "accent_classification_error"
    )
    classification = update.get(
        "accent_classification",
        {},
    )

    if not isinstance(classification, dict):
        classification = {}

    previous_status = state.get(
        "workflow_status"
    )

    if status != "completed":
        workflow_status = "failed"
        workflow_error = (
            error
            or "Accent classification failed."
        )
    elif previous_status in {"failed", "stopped"}:
        workflow_status = previous_status
        workflow_error = state.get(
            "workflow_error"
        )
    else:
        workflow_status = "completed"
        workflow_error = None

    workflow_update: Dict[str, Any] = {
        **update,
        "accent_classification_status": status,
        "accent_classification_error": error,
        "predicted_accent": classification.get(
            "predicted_accent"
        ),
        "accent_confidence": classification.get(
            "confidence"
        ),
        "accent_confidence_level": classification.get(
            "confidence_level"
        ),
        "accent_confidence_is_calibrated": classification.get(
            "confidence_is_calibrated",
            False,
        ),
        "alternative_accents": (
            classification.get(
                "top_predictions",
                [],
            )[1:]
            if isinstance(
                classification.get(
                    "top_predictions",
                    [],
                ),
                list,
            )
            else []
        ),
        "current_agent": "accent_classification_agent",
        "workflow_status": workflow_status,
        "workflow_error": workflow_error,
    }

    if error:
        workflow_update["errors"] = _append_error(
            state=state,
            error=error,
        )
    else:
        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = _merge_trace(
        state=state,
        update=update,
        agent="accent_classification_agent",
        status=status,
        message=(
            error
            or "Accent classification completed successfully."
        ),
    )

    return workflow_update
# =============================================================================
# Agent 5 wrapper
# =============================================================================

def _run_validation(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 5:
    Validation / Critic Agent.
    """

    update = validation_agent(
        dict(state)
    )

    status = update.get(
        "validation_status",
        "failed",
    )

    error = update.get(
        "validation_error"
    )

    validation_result = update.get(
        "validation_result",
        {},
    )

    if not isinstance(
        validation_result,
        dict,
    ):
        validation_result = {}

    workflow_update: Dict[str, Any] = {
        **update,

        "final_result_approved":
            validation_result.get(
                "approved"
            ),

        "confidence_adjustment":
            validation_result.get(
                "confidence_adjustment"
            ),

        "evidence_strength":
            validation_result.get(
                "evidence_strength"
            ),

        "current_agent":
            "validation_agent",

        "workflow_status": (
            "completed"
            if status == "completed"
            else "failed"
        ),

        "workflow_error":
            error,
    }

    if error:
        workflow_update["errors"] = (
            _append_error(
                state=state,
                error=error,
            )
        )
    else:
        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = (
        _merge_trace(
            state=state,
            update=update,
            agent="validation_agent",
            status=status,
            message=(
                error
                or (
                    "Validation completed successfully."
                )
            ),
        )
    )

    return workflow_update
# =============================================================================
# Agent 6 wrapper
# =============================================================================

def _run_reporting(
    state: WorkflowState,
) -> Dict[str, Any]:
    """
    Execute Agent 6:
    Final Reporting Agent.
    """

    update = reporting_agent(
        dict(state)
    )

    status = update.get(
        "reporting_status",
        "failed",
    )

    error = update.get(
        "reporting_error"
    )

    report = update.get(
        "final_report",
        "",
    )

    workflow_update: Dict[str, Any] = {
        **update,

        "final_report":
            report,

        "reporting_status":
            status,

        "reporting_error":
            error,

        "current_agent":
            "reporting_agent",

        "workflow_status": (
            "completed"
            if status == "completed"
            else "failed"
        ),

        "workflow_error":
            error,
    }

    if error:

        workflow_update["errors"] = (
            _append_error(
                state=state,
                error=error,
            )
        )

    else:

        workflow_update["errors"] = list(
            state.get("errors", [])
        )

    workflow_update["trace"] = (
        _merge_trace(
            state=state,
            update=update,
            agent="reporting_agent",
            status=status,
            message=(
                error
                or (
                    "Final report generated successfully."
                )
            ),
        )
    )

    return workflow_update
# =============================================================================
# Routing
# =============================================================================

def _route_after_video(
    state: WorkflowState,
) -> str:
    """
    Continue only when Agent 1 produced a valid audio path.
    """

    status = state.get(
        "video_processing_status"
    )

    audio_path = state.get(
        "audio_path"
    )

    if (
        status == "success"
        and audio_path
    ):
        return "continue"

    return "stop"


def _route_after_speech_to_text(
    state: WorkflowState,
) -> str:
    """
    Continue only when Agent 2 produced reliable speech.
    """

    status = state.get(
        "speech_to_text_status"
    )

    speech_detected = state.get(
        "speech_detected",
        False,
    )

    transcript = str(
        state.get("transcript") or ""
    ).strip()

    if (
        status == "completed"
        and speech_detected is True
        and transcript
    ):
        return "continue"

    return "stop"

def _route_after_accent(
    state: WorkflowState,
) -> str:
    """
    Continue only if Agent 4 completed.
    """

    status = state.get(
        "accent_classification_status"
    )

    if status == "completed":
        return "continue"

    return "stop"
def _route_after_validation(
    state: WorkflowState,
) -> str:
    """
    Continue only if Agent 5 succeeded.
    """

    status = state.get(
        "validation_status"
    )

    if status == "completed":
        return "continue"

    return "stop"
# =============================================================================
# Workflow construction
# =============================================================================

def build_workflow():
    """
    Build the workflow for Agents 1, 2, 3, 4, and 5.

    Flow:

START
  │
  ▼
video_processing
  │
  ▼
speech_to_text
  │
  ▼
linguistic_analysis
  │
  ▼
accent_classification
  │
  ▼
validation
  │
  ▼
reporting
  │
  ▼
END
    """

    graph = StateGraph(
        WorkflowState
    )

    graph.add_node(
        "video_processing",
        _run_video_processing,
    )

    graph.add_node(
        "speech_to_text",
        _run_speech_to_text,
    )

    graph.add_node(
        "linguistic_analysis",
        _run_linguistic_analysis,
    )

    graph.add_node(
        "accent_classification",
        _run_accent_classification,
    )
    graph.add_node(
    "validation",
    _run_validation,
    )

    graph.add_node(
    "reporting",
    _run_reporting,
    )

    graph.add_edge(
        START,
        "video_processing",
    )

    graph.add_conditional_edges(
        "video_processing",
        _route_after_video,
        {
            "continue": "speech_to_text",
            "stop": END,
        },
    )

    graph.add_conditional_edges(
        "speech_to_text",
        _route_after_speech_to_text,
        {
            "continue": (
                "linguistic_analysis"
            ),
            "stop": END,
        },
    )

    graph.add_edge(
        "linguistic_analysis",
        "accent_classification",
    )

    graph.add_conditional_edges(
    "accent_classification",
    _route_after_accent,
    {
        "continue": "validation",
        "stop": END,
    },
    )

    graph.add_conditional_edges(
    "validation",
    _route_after_validation,
    {
        "continue":
            "reporting",

        "stop":
            END,
    },
    )

    graph.add_edge(
    "reporting",
    END,
    )

    return graph.compile()


workflow = build_workflow()


# =============================================================================
# Public workflow runner
# =============================================================================

def run_workflow(
    video_url: str,
    run_id: Optional[str] = None,
) -> WorkflowState:
    """
    Run Agents 1, 2, 3, and 4 for a public video/media URL.
    """

    initial_state: WorkflowState = {
        "video_url": video_url,
        "workflow_status": "running",
        "workflow_error": None,
        "errors": [],
        "trace": [],
    }

    if run_id:
        initial_state["run_id"] = run_id

    return workflow.invoke(
        initial_state
    )


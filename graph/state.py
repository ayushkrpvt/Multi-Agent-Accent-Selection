from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class WorkflowState(TypedDict, total=False):
    """
    Shared workflow state used across all agents.
    """

    # =========================================================================
    # Initial Input
    # =========================================================================

    run_id: str

    video_url: str

    input_file_path: Optional[str]

    # =========================================================================
    # Agent 1: Video Processing
    # =========================================================================

    video_processing: Dict[str, Any]

    video_processing_status: str

    video_processing_error: Optional[str]

    source_type: Optional[str]

    original_url: Optional[str]

    video_title: Optional[str]

    video_uploader: Optional[str]

    media_path: Optional[str]

    audio_path: Optional[str]

    audio_duration_seconds: Optional[float]

    audio_sample_rate: Optional[int]

    audio_channels: Optional[int]

    audio_file_size_bytes: Optional[int]

    # =========================================================================
    # Agent 2: Speech To Text
    # =========================================================================

    transcript: str

    raw_transcript: str

    detected_language: Optional[str]

    language_probability: Optional[float]

    transcription_segments: List[Dict[str, Any]]

    speech_detected: bool

    transcript_word_count: int

    average_word_probability: float

    transcription_rejection_reasons: List[str]

    vad_used: bool

    retried_without_vad: bool

    speech_to_text_status: str

    speech_to_text_error: Optional[str]

    # =========================================================================
    # Agent 3: Linguistic Analysis
    # =========================================================================

    linguistic_analysis: Dict[str, Any]

    linguistic_analysis_status: str

    linguistic_analysis_error: Optional[str]

    linguistic_model_provider: Optional[str]

    linguistic_model_name: Optional[str]

    # =========================================================================
    # Agent 4: Accent Classification
    # =========================================================================

    accent_classification: Dict[str, Any]

    accent_classification_status: str

    accent_classification_error: Optional[str]

    predicted_accent: Optional[str]

    accent_confidence: Optional[float]

    accent_confidence_level: Optional[str]

    accent_confidence_is_calibrated: bool

    alternative_accents: List[Dict[str, Any]]

    acoustic_features: List[Dict[str, Any]]

    multiple_speakers_detected: Optional[bool]

    audio_quality: Optional[str]

    sufficient_audio: Optional[bool]

    # =========================================================================
    # Agent 5: Validation
    # =========================================================================

    validation_result: Dict[str, Any]

    validation_status: str

    validation_error: Optional[str]

    linguistic_analysis_valid: Optional[bool]

    accent_classification_valid: Optional[bool]

    final_result_approved: Optional[bool]

    confidence_adjustment: Optional[str]

    evidence_strength: Optional[str]

    validation_issues: List[Dict[str, Any]]

    corrected_linguistic_analysis: Optional[
        Dict[str, Any]
    ]

    corrected_accent_classification: Optional[
        Dict[str, Any]
    ]

    # =========================================================================
    # Agent 6: Reporting
    # =========================================================================

    final_report: Optional[str]

    # Structured report used for the Markdown view and the PDF export.
    report_data: Dict[str, Any]

    reporting_status: Optional[str]

    reporting_error: Optional[str]

    # =========================================================================
    # Workflow Control
    # =========================================================================

    current_agent: Optional[str]

    workflow_status: str

    workflow_error: Optional[str]

    errors: List[str]

    trace: List[Dict[str, Any]]

    # Exactly what each agent returned, keyed by agent name (for the UI).
    agent_outputs: Dict[str, Any]

    started_at: Optional[str]

    finished_at: Optional[str]
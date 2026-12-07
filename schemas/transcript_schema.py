from typing import Literal, Optional

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    word: str
    start: Optional[float] = Field(
        default=None,
        ge=0,
    )
    end: Optional[float] = Field(
        default=None,
        ge=0,
    )
    probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )


class WhisperAgentSegment(BaseModel):
    id: int = Field(ge=0)

    start: float = Field(ge=0)
    end: float = Field(ge=0)

    text: str

    words: list[WordTimestamp] = Field(
        default_factory=list,
    )


class SpeechToTextAgentUpdate(BaseModel):
    audio_path: Optional[str] = None

    transcript: str

    detected_language: Optional[str] = None

    language_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    audio_duration_seconds: Optional[float] = Field(
        default=None,
        ge=0,
    )

    transcription_segments: list[
        WhisperAgentSegment
    ] = Field(
        default_factory=list,
    )

    speech_to_text_status: Literal[
        "completed",
        "failed",
    ]

    speech_to_text_error: Optional[str] = None


class TranscriptSegment(BaseModel):
    segment_id: int = Field(ge=0)

    start: float = Field(ge=0)
    end: float = Field(ge=0)

    text: str

    duration_seconds: float = Field(ge=0)

    average_log_probability: Optional[float] = None

    no_speech_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    compression_ratio: Optional[float] = Field(
        default=None,
        ge=0,
    )

    words: list[WordTimestamp] = Field(
        default_factory=list,
    )


class SpeechToTextResult(BaseModel):
    status: Literal[
        "success",
        "insufficient_speech",
        "non_english",
        "failed",
    ]

    run_id: str
    audio_path: str

    model_name: str
    device: str
    compute_type: str

    detected_language: Optional[str] = None

    language_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    transcript: str = ""

    segments: list[TranscriptSegment] = Field(
        default_factory=list,
    )

    audio_duration_seconds: Optional[float] = Field(
        default=None,
        ge=0,
    )

    duration_after_vad_seconds: Optional[float] = Field(
        default=None,
        ge=0,
    )

    usable_speech_seconds: float = Field(
        default=0,
        ge=0,
    )

    silence_seconds: Optional[float] = Field(
        default=None,
        ge=0,
    )

    silence_ratio: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    word_count: int = Field(
        default=0,
        ge=0,
    )

    segment_count: int = Field(
        default=0,
        ge=0,
    )

    average_no_speech_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    transcript_path: Optional[str] = None

    warning: Optional[str] = None

    error_code: Optional[str] = None
    error_message: Optional[str] = None
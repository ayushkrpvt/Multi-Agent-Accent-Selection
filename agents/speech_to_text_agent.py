from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional
from faster_whisper import WhisperModel
from schemas.transcript_schema import (
    SpeechToTextAgentUpdate,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

WHISPER_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "whisper"
    / "faster-whisper-small"
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

_whisper_model: Optional[WhisperModel] = None


def get_whisper_model() -> WhisperModel:
    """
    Load the Faster-Whisper model from the local model directory.

    No model files are downloaded from the internet.
    """

    global _whisper_model

    if _whisper_model is not None:
        return _whisper_model

    required_files = [
        WHISPER_MODEL_PATH / "config.json",
        WHISPER_MODEL_PATH / "model.bin",
        WHISPER_MODEL_PATH / "tokenizer.json",
    ]

    missing_files = [
        str(file_path)
        for file_path in required_files
        if not file_path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "The local Faster-Whisper model is incomplete.\n"
            f"Model directory: {WHISPER_MODEL_PATH}\n"
            "Missing files:\n- "
            + "\n- ".join(missing_files)
        )

    logger.info(
        "Loading local Faster-Whisper model from: %s",
        WHISPER_MODEL_PATH,
    )

    _whisper_model = WhisperModel(
        model_size_or_path=str(WHISPER_MODEL_PATH),
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )

    logger.info("Local Faster-Whisper model loaded successfully.")

    return _whisper_model


# ---------------------------------------------------------------------------
# Audio path resolution
# ---------------------------------------------------------------------------

def resolve_audio_path(state: Dict[str, Any]) -> Path:
    """
    Find the audio file from the workflow state.

    Supported state fields:
        audio_path
        audio_file
        input_audio_path
        downloaded_audio_path

    If none of those fields exists, the function searches under:
        artifacts/<run_id>/

    Supported extensions:
        .wav, .mp3, .m4a, .mp4, .webm, .ogg, .flac, .aac
    """

    possible_state_keys = [
        "audio_path",
        "audio_file",
        "input_audio_path",
        "downloaded_audio_path",
    ]

    for key in possible_state_keys:
        value = state.get(key)

        if not value:
            continue

        audio_path = Path(str(value)).expanduser()

        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path

        audio_path = audio_path.resolve()

        if audio_path.exists() and audio_path.is_file():
            return audio_path

    run_id = state.get("run_id")

    if run_id:
        run_directory = ARTIFACTS_DIR / str(run_id)

        if run_directory.exists():
            supported_extensions = {
                ".wav",
                ".mp3",
                ".m4a",
                ".mp4",
                ".webm",
                ".ogg",
                ".flac",
                ".aac",
            }

            audio_files = sorted(
                file_path
                for file_path in run_directory.rglob("*")
                if file_path.is_file()
                and file_path.suffix.lower() in supported_extensions
            )

            if audio_files:
                return audio_files[0].resolve()

    available_keys = ", ".join(sorted(state.keys()))

    raise FileNotFoundError(
        "Speech-to-Text Agent could not find an audio file.\n"
        "Provide one of these state fields:\n"
        "  audio_path\n"
        "  audio_file\n"
        "  input_audio_path\n"
        "  downloaded_audio_path\n\n"
        f"Current state keys: {available_keys or 'none'}"
    )


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_audio(audio_path: Path) -> Dict[str, Any]:
    """
    Transcribe an audio or video file with the local Faster-Whisper model.
    """

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file does not exist: {audio_path}"
        )

    model = get_whisper_model()

    logger.info("Transcribing audio file: %s", audio_path)

    segments_generator, info = model.transcribe(
    str(audio_path),
    language="en",
    beam_size=5,
    vad_filter=False,
    condition_on_previous_text=False,
    word_timestamps=True,
)

    transcript_parts = []
    segment_results = []

    for segment in segments_generator:
        segment_text = segment.text.strip()

        if not segment_text:
            continue

        transcript_parts.append(segment_text)

        words = []

        if segment.words:
            for word in segment.words:
                words.append(
                    {
                        "word": word.word.strip(),
                        "start": round(word.start, 3)
                        if word.start is not None
                        else None,
                        "end": round(word.end, 3)
                        if word.end is not None
                        else None,
                        "probability": round(word.probability, 4)
                        if word.probability is not None
                        else None,
                    }
                )

        segment_results.append(
            {
                "id": segment.id,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment_text,
                "words": words,
            }
        )

    transcript = " ".join(transcript_parts).strip()

    if not transcript:
        logger.warning(
            "No speech was detected in audio file: %s",
            audio_path,
        )

    language_probability = getattr(
        info,
        "language_probability",
        None,
    )

    duration = getattr(info, "duration", None)

    return {
        "transcript": transcript,
        "detected_language": info.language,
        "language_probability": (
            round(language_probability, 4)
            if language_probability is not None
            else None
        ),
        "audio_duration_seconds": (
            round(duration, 3)
            if duration is not None
            else None
        ),
        "segments": segment_results,
    }


# ---------------------------------------------------------------------------
# LangGraph agent/node
# ---------------------------------------------------------------------------

def speech_to_text_agent(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    LangGraph Speech-to-Text Agent.

    Expected input state:
    {
        "run_id": "20261201_123256_08f7978d",
        "audio_path": "artifacts/.../audio.wav"
    }

    Returned state update:
    {
        "audio_path": "...",
        "transcript": "...",
        "detected_language": "en",
        "language_probability": 0.99,
        "audio_duration_seconds": 25.4,
        "transcription_segments": [...],
        "speech_to_text_status": "completed",
        "speech_to_text_error": None
    }
    """

    try:
        audio_path = resolve_audio_path(state)
        result = transcribe_audio(audio_path)

        logger.info(
            "Speech-to-Text Agent completed. "
            "Language=%s, characters=%s",
            result["detected_language"],
            len(result["transcript"]),
        )

        validated_result = SpeechToTextAgentUpdate.model_validate(
            {
                "audio_path": str(audio_path),
                "transcript": result["transcript"],
                "detected_language": result["detected_language"],
                "language_probability": result[
                    "language_probability"
                ],
                "audio_duration_seconds": result[
                    "audio_duration_seconds"
                ],
                "transcription_segments": result["segments"],
                "speech_to_text_status": "completed",
                "speech_to_text_error": None,
            }
        )

        return validated_result.model_dump(
            exclude_unset=True
        )

    except Exception as exc:
        error_message = (
            f"Speech-to-Text Agent failed: {exc}"
        )

        logger.exception(error_message)

        validated_result = SpeechToTextAgentUpdate.model_validate(
            {
                "transcript": "",
                "detected_language": None,
                "language_probability": None,
                "audio_duration_seconds": None,
                "transcription_segments": [],
                "speech_to_text_status": "failed",
                "speech_to_text_error": error_message,
            }
        )

        return validated_result.model_dump(
            exclude_unset=True
        )


# ---------------------------------------------------------------------------
# Optional direct-file helper
# ---------------------------------------------------------------------------

def transcribe_file(audio_file_path: str) -> Dict[str, Any]:
    """
    Transcribe one file without constructing the workflow state manually.

    Example:
        result = transcribe_file("sample.wav")
        print(result["transcript"])
    """

    return speech_to_text_agent(
        {
            "audio_path": audio_file_path,
        }
    )
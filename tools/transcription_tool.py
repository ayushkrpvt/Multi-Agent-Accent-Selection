from pathlib import Path
from threading import Lock
from typing import Any, Optional

from faster_whisper import WhisperModel


class TranscriptionError(RuntimeError):
    """Raised when speech transcription fails."""


_MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}
_MODEL_LOCK = Lock()


def get_whisper_model(
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    """
    Load the Whisper model once and reuse it for later requests.

    The first call downloads the model. Subsequent calls reuse the
    in-memory model while the Python process remains active.
    """
    cache_key = (
        model_name,
        device,
        compute_type,
    )

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                download_root="models/whisper",
            )

        except Exception as exc:
            raise TranscriptionError(
                "Unable to load the Whisper model. "
                "The first run requires access to download the model. "
                f"Original error: {exc}"
            ) from exc

        _MODEL_CACHE[cache_key] = model

    return model


def _safe_round(
    value: Optional[float],
    digits: int = 4,
) -> Optional[float]:
    if value is None:
        return None

    return round(
        float(value),
        digits,
    )


def transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict[str, Any]:
    """
    Transcribe audio with automatic language detection,
    VAD filtering, segment timestamps and word timestamps.
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise TranscriptionError(
            f"Audio file does not exist: {audio_path}"
        )

    if not audio_path.is_file():
        raise TranscriptionError(
            f"Audio path is not a file: {audio_path}"
        )

    if audio_path.stat().st_size <= 44:
        raise TranscriptionError(
            "Audio file is empty or invalid."
        )

    model = get_whisper_model(
        model_name=model_name,
        device=device,
        compute_type=compute_type,
    )

    try:
        segment_generator, information = model.transcribe(
            str(audio_path),

            # Do not set language="en".
            # Leaving it unset enables language detection.
            language=None,

            task="transcribe",
            beam_size=5,

            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
            },

            word_timestamps=True,

            condition_on_previous_text=False,

            temperature=0.0,
        )

        # The result is a generator. Transcription occurs
        # when it is converted to a list.
        raw_segments = list(segment_generator)

    except Exception as exc:
        raise TranscriptionError(
            f"Whisper transcription failed: {exc}"
        ) from exc

    segments: list[dict[str, Any]] = []
    transcript_parts: list[str] = []

    for segment in raw_segments:
        segment_text = segment.text.strip()

        segment_start = max(
            0.0,
            float(segment.start),
        )
        segment_end = max(
            segment_start,
            float(segment.end),
        )

        words: list[dict[str, Any]] = []

        for word in segment.words or []:
            word_text = word.word.strip()

            if not word_text:
                continue

            word_start = (
                max(0.0, float(word.start))
                if word.start is not None
                else None
            )

            word_end = (
                max(0.0, float(word.end))
                if word.end is not None
                else None
            )

            words.append(
                {
                    "word": word_text,
                    "start": _safe_round(
                        word_start,
                        3,
                    ),
                    "end": _safe_round(
                        word_end,
                        3,
                    ),
                    "probability": _safe_round(
                        word.probability,
                        4,
                    ),
                }
            )

        if segment_text:
            transcript_parts.append(
                segment_text
            )

        segments.append(
            {
                "segment_id": int(segment.id),
                "start": round(
                    segment_start,
                    3,
                ),
                "end": round(
                    segment_end,
                    3,
                ),
                "text": segment_text,
                "duration_seconds": round(
                    segment_end - segment_start,
                    3,
                ),
                "average_log_probability": _safe_round(
                    segment.avg_logprob,
                    4,
                ),
                "no_speech_probability": _safe_round(
                    segment.no_speech_prob,
                    4,
                ),
                "compression_ratio": _safe_round(
                    segment.compression_ratio,
                    4,
                ),
                "words": words,
            }
        )

    transcript = " ".join(
        transcript_parts
    ).strip()

    audio_duration = float(
        information.duration or 0
    )

    duration_after_vad = float(
        information.duration_after_vad or 0
    )

    usable_speech_seconds = sum(
        segment["duration_seconds"]
        for segment in segments
        if segment["text"]
    )

    # Do not allow overlapping segments or rounding
    # to produce more usable speech than total duration.
    usable_speech_seconds = min(
        usable_speech_seconds,
        audio_duration,
    )

    silence_seconds = max(
        0.0,
        audio_duration - duration_after_vad,
    )

    silence_ratio = (
        silence_seconds / audio_duration
        if audio_duration > 0
        else 0.0
    )

    valid_no_speech_values = [
        segment["no_speech_probability"]
        for segment in segments
        if segment["no_speech_probability"] is not None
    ]

    average_no_speech_probability = (
        sum(valid_no_speech_values)
        / len(valid_no_speech_values)
        if valid_no_speech_values
        else None
    )

    word_count = sum(
        len(segment["words"])
        for segment in segments
    )

    # If word timestamps are unavailable for any
    # reason, use whitespace tokens as a fallback.
    if word_count == 0 and transcript:
        word_count = len(
            transcript.split()
        )

    return {
        "model_name": model_name,
        "device": device,
        "compute_type": compute_type,
        "detected_language": information.language,
        "language_probability": _safe_round(
            information.language_probability,
            4,
        ),
        "audio_duration_seconds": round(
            audio_duration,
            3,
        ),
        "duration_after_vad_seconds": round(
            duration_after_vad,
            3,
        ),
        "usable_speech_seconds": round(
            usable_speech_seconds,
            3,
        ),
        "silence_seconds": round(
            silence_seconds,
            3,
        ),
        "silence_ratio": round(
            min(max(silence_ratio, 0.0), 1.0),
            4,
        ),
        "transcript": transcript,
        "segments": segments,
        "word_count": word_count,
        "segment_count": len(segments),
        "average_no_speech_probability": _safe_round(
            average_no_speech_probability,
            4,
        ),
    }
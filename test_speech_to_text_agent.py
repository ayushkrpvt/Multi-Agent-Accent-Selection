from pathlib import Path

from agents import speech_to_text_agent


def test_speech_to_text_agent_validates_successful_result(
    monkeypatch,
):
    monkeypatch.setattr(
        speech_to_text_agent,
        "resolve_audio_path",
        lambda state: Path("audio.wav"),
    )
    monkeypatch.setattr(
        speech_to_text_agent,
        "transcribe_audio",
        lambda audio_path: {
            "transcript": "Hello there.",
            "detected_language": "en",
            "language_probability": 0.98,
            "audio_duration_seconds": 2.5,
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 2.5,
                    "text": "Hello there.",
                    "words": [
                        {
                            "word": "Hello",
                            "start": 0.0,
                            "end": 1.0,
                            "probability": 0.99,
                        },
                    ],
                },
            ],
        },
    )

    result = speech_to_text_agent.speech_to_text_agent({})

    assert result["speech_to_text_status"] == "completed"
    assert result["transcript"] == "Hello there."
    assert result["transcription_segments"][0]["id"] == 0


def test_speech_to_text_agent_returns_failure_for_invalid_result(
    monkeypatch,
):
    monkeypatch.setattr(
        speech_to_text_agent,
        "resolve_audio_path",
        lambda state: Path("audio.wav"),
    )
    monkeypatch.setattr(
        speech_to_text_agent,
        "transcribe_audio",
        lambda audio_path: {
            "transcript": "Hello there.",
            "detected_language": "en",
            "language_probability": 1.5,
            "audio_duration_seconds": 2.5,
            "segments": [],
        },
    )

    result = speech_to_text_agent.speech_to_text_agent({})

    assert result["speech_to_text_status"] == "failed"
    assert result["transcript"] == ""
    assert "language_probability" in result["speech_to_text_error"]

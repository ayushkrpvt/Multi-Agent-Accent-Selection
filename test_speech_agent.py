import json
from pathlib import Path

from agents.speech_to_text_agent import speech_to_text_agent

run_id = "20261203_055114_e1bde4e8"

state = {
    "run_id": run_id,
    "audio_path": str(
        Path("data")
        / "audio"
        / run_id
        / "normalized_audio.wav"
    ),
    "trace": [],
    "errors": [],
}

result = speech_to_text_agent(state)

print(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    )
)
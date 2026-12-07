import json

from tools import validation_tools
from tools import ollama_tools


def test_invoke_validation_agent_uses_ollama(
    monkeypatch,
):
    expected_result = {
        "agent": "accent_validation_agent",
        "predicted_accent": "Indian English",
        "approved": True,
        "confidence_adjustment": "maintain",
        "evidence_strength": "moderate",
        "supporting_evidence": [
            {"item": "Healthy score margin."},
            4,
        ],
        "conflicting_evidence": [
            {"item": "Audio sample is short."},
        ],
        "alternative_hypotheses": [],
    }
    captured = {}

    class FakeOllama:
        def bind(self, **kwargs):
            captured["bound_options"] = kwargs
            return self

        def invoke(self, prompt):
            captured["prompt"] = prompt
            return type(
                "FakeResponse",
                (),
                {"content": json.dumps(expected_result)},
            )()

    monkeypatch.setattr(
        validation_tools,
            "get_local_llm",
            lambda: FakeOllama(),
    )

    result = validation_tools.invoke_validation_agent(
        {"predicted_accent": "Indian English"}
    )

    assert result.approved is True
    assert result.supporting_evidence == [
        "Healthy score margin.",
        "4",
    ]
    assert result.conflicting_evidence == [
        "Audio sample is short."
    ]
    assert result.reasoning == "No reasoning supplied."
    assert captured["bound_options"] == {"format": "json"}
    assert "Indian English" in captured["prompt"]
    assert "supporting_evidence must be a list of strings." in (
        captured["prompt"]
    )


def test_invoke_validation_agent_defaults_missing_optional_fields(
    monkeypatch,
):
    response_data = {
        "agent": "accent_validation_agent",
        "predicted_accent": "Indian English",
        "approved": True,
        "confidence_adjustment": "maintain",
        "reason": "The prediction is supported.",
    }

    class FakeOllama:
        def bind(self, **kwargs):
            return self

        def invoke(self, prompt):
            return type(
                "FakeResponse",
                (),
                {"content": json.dumps(response_data)},
            )()

    monkeypatch.setattr(
        validation_tools,
        "get_local_llm",
        lambda: FakeOllama(),
    )

    result = validation_tools.invoke_validation_agent(
        {"predicted_accent": "Indian English"}
    )

    assert result.evidence_strength == "moderate"
    assert result.confidence_adjustment == "maintain"
    assert result.supporting_evidence == []
    assert result.conflicting_evidence == []
    assert result.alternative_hypotheses == []
    assert result.reasoning == "The prediction is supported."


def test_get_local_llm_is_cached_with_shared_settings(
    monkeypatch,
):
    captured = {}

    class FakeOllama:
        def __init__(self, **kwargs):
            captured["configuration"] = kwargs

    monkeypatch.setattr(
        ollama_tools,
        "ChatOllama",
        FakeOllama,
    )
    ollama_tools.get_local_llm.cache_clear()

    try:
        first = ollama_tools.get_local_llm()
        second = ollama_tools.get_local_llm()
    finally:
        ollama_tools.get_local_llm.cache_clear()

    from config import settings

    assert first is second
    assert captured["configuration"] == {
        "model": settings.OLLAMA_MODEL_NAME,
        "base_url": settings.OLLAMA_BASE_URL,
        "temperature": settings.OLLAMA_TEMPERATURE,
        "num_ctx": settings.OLLAMA_NUM_CTX,
        "client_kwargs": {
            "timeout": settings.OLLAMA_REQUEST_TIMEOUT_SECONDS,
        },
    }

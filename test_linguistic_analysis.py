import json

import pytest

from schemas.linguistic_analysis_schema import (
    LinguisticLLMResponse,
)
from agents.linguistic_analysis_agent import (
    linguistic_analysis_agent,
)
from tools.linguistic_analysis_tools import (
    ground_linguistic_analysis,
    invoke_linguistic_analysis,
)


def test_ground_linguistic_analysis_removes_unquoted_features():
    analysis = LinguisticLLMResponse.model_validate(
        {
            "summary": "Informal language.",
            "vocabulary_analysis": {
                "lexical_register": "informal",
                "features": [
                    {
                        "feature_name": "Informal phrase",
                        "evidence": "quite chilly",
                        "explanation": "An informal expression.",
                    },
                    {
                        "feature_name": "Unsupported phrase",
                        "evidence": "super cold",
                        "explanation": "An informal expression.",
                    },
                ],
            },
            "grammar_analysis": {
                "sentence_complexity": "simple",
                "features": [],
            },
        }
    )

    result = ground_linguistic_analysis(
        analysis,
        "It is quite chilly today.",
    )

    assert [
        feature["feature_name"]
        for feature in result["vocabulary_analysis"]["features"]
    ] == ["Informal phrase"]
    assert result["rejected_ungrounded_features"] == [
        {
            "category": "vocabulary",
            "feature_name": "Unsupported phrase",
            "evidence": "super cold",
            "reason": (
                "Evidence was not found as an exact "
                "quotation in the transcript."
            ),
        }
    ]


def test_linguistic_analysis_agent_returns_grounded_result(
    monkeypatch,
):
    transcript = (
        "Today the weather is quite chilly, and we decided "
        "to walk through the old market before having lunch "
        "with friends."
    )
    model_response = LinguisticLLMResponse.model_validate(
        {
            "summary": "The speaker uses conversational language.",
            "vocabulary_analysis": {
                "lexical_register": "informal",
                "features": [
                    {
                        "feature_name": "Informal phrase",
                        "evidence": "quite chilly",
                        "explanation": "A casual description of the weather.",
                    },
                    {
                        "feature_name": "Unsupported phrase",
                        "evidence": "very cold",
                        "explanation": "A phrase not present in the transcript.",
                    },
                ],
            },
            "grammar_analysis": {
                "sentence_complexity": "moderate",
                "features": [],
            },
        }
    )

    def fake_invoke_linguistic_analysis(transcript: str):
        return model_response

    monkeypatch.setattr(
        "agents.linguistic_analysis_agent.invoke_linguistic_analysis",
        fake_invoke_linguistic_analysis,
    )

    result = linguistic_analysis_agent(
        {
            "speech_to_text_status": "completed",
            "speech_detected": True,
            "transcript": transcript,
        }
    )

    assert result["linguistic_analysis_status"] == "completed"
    assert result["linguistic_analysis_error"] is None
    assert result["linguistic_model_provider"] == "ollama"
    analysis = result["linguistic_analysis"]
    assert analysis["model_provider"] == "ollama"
    assert analysis["word_count"] == 20
    assert [
        feature["feature_name"]
        for feature in analysis["vocabulary_analysis"]["features"]
    ] == ["Informal phrase"]
    assert analysis["rejected_ungrounded_features"] == [
        {
            "category": "vocabulary",
            "feature_name": "Unsupported phrase",
            "evidence": "very cold",
            "reason": (
                "Evidence was not found as an exact "
                "quotation in the transcript."
            ),
        }
    ]


def test_invoke_linguistic_analysis_uses_ollama(
    monkeypatch,
):
    model_response = LinguisticLLMResponse.model_validate(
        {
            "summary": "The transcript is conversational.",
            "vocabulary_analysis": {
                "lexical_register": "informal",
                "features": [],
            },
            "grammar_analysis": {
                "sentence_complexity": "simple",
                "features": [],
            },
        }
    )
    prompts = []

    class FakeOllama:
        def bind(self, **kwargs):
            assert kwargs == {"format": "json"}
            return self

        def invoke(self, prompt):
            prompts.append(prompt)
            return type(
                "FakeResponse",
                (),
                {"content": model_response.model_dump_json()},
            )()

    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.load_linguistic_prompt",
        lambda transcript: f"Analyze: {transcript}",
    )
    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.get_local_llm",
        lambda: FakeOllama(),
    )

    result = invoke_linguistic_analysis(
        "A short transcript."
    )

    assert result == model_response
    assert prompts == ["Analyze: A short transcript."]


def test_invoke_linguistic_analysis_drops_empty_evidence(
    monkeypatch,
):
    model_response = {
        "summary": "The transcript has several language features.",
        "vocabulary_analysis": {
            "lexical_register": "neutral",
            "features": [
                {
                    "feature_name": "Empty vocabulary evidence",
                    "evidence": "",
                    "explanation": "No quote was returned.",
                },
            ],
        },
        "grammar_analysis": {
            "sentence_complexity": "simple",
            "features": [],
        },
        "regional_phrases": [
            {
                "feature_name": "Empty regional evidence",
                "evidence": "   ",
                "explanation": "No quote was returned.",
            },
        ],
        "idioms": [],
        "discourse_features": [],
    }

    class FakeOllama:
        def bind(self, **kwargs):
            return self

        def invoke(self, prompt):
            return type(
                "FakeResponse",
                (),
                {"content": json.dumps(model_response)},
            )()

    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.load_linguistic_prompt",
        lambda transcript: f"Analyze: {transcript}",
    )
    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.get_local_llm",
        lambda: FakeOllama(),
    )

    transcript = (
        "Today the weather is quite chilly, and we decided "
        "to walk through the old market before having lunch "
        "with friends."
    )

    result = linguistic_analysis_agent(
        {
            "speech_to_text_status": "completed",
            "speech_detected": True,
            "transcript": transcript,
        }
    )

    assert result["linguistic_analysis_status"] == "completed"
    assert result["linguistic_analysis_error"] is None
    analysis = result["linguistic_analysis"]
    assert analysis["vocabulary_analysis"]["features"] == []
    assert analysis["regional_phrases"] == []
    assert analysis["limitations"] == [
        "2 linguistic feature(s) were omitted because they had no "
        "non-empty evidence quote."
    ]


@pytest.mark.parametrize(
    ("lexical_register", "sentence_complexity"),
    [
        ("formal | informal", "simple | moderate"),
        ("formal, informal", "simple, moderate"),
    ],
)
def test_invoke_linguistic_analysis_normalizes_enum_values(
    monkeypatch,
    lexical_register,
    sentence_complexity,
):
    model_response = {
        "summary": "The transcript uses mixed linguistic patterns.",
        "vocabulary_analysis": {
            "lexical_register": lexical_register,
            "features": [],
        },
        "grammar_analysis": {
            "sentence_complexity": sentence_complexity,
            "features": [],
        },
    }

    class FakeOllama:
        def bind(self, **kwargs):
            return self

        def invoke(self, prompt):
            return type(
                "FakeResponse",
                (),
                {"content": json.dumps(model_response)},
            )()

    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.load_linguistic_prompt",
        lambda transcript: f"Analyze: {transcript}",
    )
    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.get_local_llm",
        lambda: FakeOllama(),
    )

    result = invoke_linguistic_analysis("A short transcript.")

    assert result.vocabulary_analysis.lexical_register == "mixed"
    assert result.grammar_analysis.sentence_complexity == "mixed"


def test_invoke_linguistic_analysis_preserves_informal_register(
    monkeypatch,
):
    model_response = {
        "summary": "The transcript uses informal vocabulary.",
        "vocabulary_analysis": {
            "lexical_register": "informal",
            "features": [],
        },
        "grammar_analysis": {
            "sentence_complexity": "complex",
            "features": [],
        },
    }

    class FakeOllama:
        def bind(self, **kwargs):
            return self

        def invoke(self, prompt):
            return type(
                "FakeResponse",
                (),
                {"content": json.dumps(model_response)},
            )()

    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.load_linguistic_prompt",
        lambda transcript: f"Analyze: {transcript}",
    )
    monkeypatch.setattr(
        "tools.linguistic_analysis_tools.get_local_llm",
        lambda: FakeOllama(),
    )

    result = invoke_linguistic_analysis("A short transcript.")

    assert result.vocabulary_analysis.lexical_register == "informal"

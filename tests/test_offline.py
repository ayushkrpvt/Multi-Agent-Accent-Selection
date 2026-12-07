"""
Offline tests: no Ollama, no YouTube, no models needed.

Run:  pytest
"""

from __future__ import annotations

import numpy as np
import pytest

from schemas.linguistic_analysis_schema import LinguisticLLMResponse


TRANSCRIPT = (
    "Good morning everyone. So today I will discuss about the project timeline. "
    "Actually the client asked us to prepone the meeting, so kindly do the needful. "
    "We went to the car park at the weekend. I also talked about England a lot."
)


# ----------------------------------------------------------------- Agent 3

def test_repair_fixes_common_llm_mistakes():
    from tools.linguistic_analysis_tools import repair_llm_response

    raw = {
        "summary": "",
        "vocabulary_analysis": {"lexical_register": "formal | informal", "features": {"feature_name": "x", "evidence": "y"}},
        "grammar_analysis": [],
        "idioms": "none",
        "accent_indicators": [{"feature_name": "prepone", "evidence": "prepone", "variety": "india", "strength": "very strong"}],
        "unexpected": 1,
    }
    fixed = repair_llm_response(raw)
    parsed = LinguisticLLMResponse.model_validate(fixed)

    assert parsed.vocabulary_analysis.lexical_register == "mixed"
    assert parsed.grammar_analysis.sentence_complexity == "unclear"
    assert len(parsed.vocabulary_analysis.features) == 1
    assert parsed.idioms == []
    assert parsed.accent_indicators[0].associated_variety == "Indian English"
    assert parsed.accent_indicators[0].strength == "strong"


def test_grounding_is_fuzzy_and_filters_place_mentions():
    from tools.linguistic_analysis_tools import ground_linguistic_analysis

    response = LinguisticLLMResponse.model_validate({
        "summary": "s",
        "vocabulary_analysis": {"lexical_register": "neutral", "features": [
            {"feature_name": "Verb 'prepone'", "evidence": "PREPONE the meeting", "explanation": "e"},
            {"feature_name": "Invented", "evidence": "this text is not there", "explanation": "e"},
        ]},
        "grammar_analysis": {"sentence_complexity": "simple", "features": []},
        "regional_phrases": [
            {"feature_name": "Regional phrase", "evidence": "talked about England", "explanation": "e"},
        ],
        "accent_indicators": [
            {"indicator": "prepone", "evidence": "prepone", "associated_variety": "British English",
             "strength": "weak", "explanation": "e"},
        ],
    })
    grounded = ground_linguistic_analysis(response, TRANSCRIPT)

    assert [f["evidence"] for f in grounded["vocabulary_analysis"]["features"]] == ["PREPONE the meeting"]
    assert grounded["regional_phrases"] == []
    reasons = " ".join(r["reason"] for r in grounded["rejected_ungrounded_features"])
    assert "not found" in reasons and "place" in reasons
    # Lexicon corrects the LLM's variety for a known term.
    assert grounded["accent_indicators"][0]["associated_variety"] == "Indian English"


def test_lexicon_scan_and_signals():
    from tools.linguistic_analysis_tools import compute_variety_signals, scan_regional_lexicon

    matches = scan_regional_lexicon(TRANSCRIPT)
    terms = {m["term"] for m in matches}
    assert {"prepone", "do the needful", "discuss about", "car park", "at the weekend"} <= terms

    signals = compute_variety_signals([], matches)
    assert next(iter(signals)) == "Indian English"


# ----------------------------------------------------------------- Agent 4

def test_probabilities_and_linguistic_combination():
    from agents.accent_classification_agent import combine_evidence
    from config.settings import ACCENT_TO_VARIETY
    from tools.accent_classification_tools import (
        cosine_to_probabilities,
        linguistic_support_distribution,
    )

    probs = cosine_to_probabilities(np.array([0.42, 0.38, 0.1]))
    assert abs(probs.sum() - 1) < 1e-6 and probs[0] > probs[1] > probs[2]

    audio = {"canada": 0.41, "us": 0.26, "england": 0.33}
    support = linguistic_support_distribution({"American English": 2.0}, ACCENT_TO_VARIETY, list(audio))
    assert support["us"] == 1.0 and support["canada"] == 0.0

    combined = combine_evidence(audio, support)
    assert max(combined, key=combined.get) == "us"
    assert abs(sum(combined.values()) - 1) < 1e-6
    assert combine_evidence(audio, {}) == audio


def test_speech_regions_merge_and_windows():
    from tools.accent_classification_tools import extract_speech, split_windows

    sr = 16000
    wave = np.ones(sr * 60, dtype=np.float32)
    segments = [{"start": 1, "end": 10}, {"start": 9.9, "end": 20}, {"start": 40, "end": 50}]
    speech, seconds, used = extract_speech(wave, segments)
    assert used and 29 < seconds < 31
    assert len(split_windows(speech)) == 3


# ----------------------------------------------------------------- Agent 5

def _state(confidence=0.8, margin=0.5, agreement=1.0, signals=None, speech=40):
    return {
        "transcript": "word " * 80,
        "accent_classification": {
            "predicted_accent": "us",
            "confidence": confidence,
            "probability_margin": margin,
            "second_prediction": "canada",
            "speech_seconds": speech,
            "segment_analysis": {"performed": True, "agreement": agreement, "segments_analysed": 4,
                                 "votes": {"us": int(agreement * 4), "canada": 4 - int(agreement * 4)}},
            "top_predictions": [
                {"accent": "us", "probability": confidence, "combined_score": confidence, "score": 0.5},
                {"accent": "canada", "probability": confidence - margin, "combined_score": confidence - margin, "score": 0.4},
            ],
        },
        "linguistic_analysis": {"variety_signals": signals or {}, "word_count": 80},
    }


def test_validation_rules_without_llm(monkeypatch):
    import tools.validation_tools as vt

    def no_llm(_):
        raise RuntimeError("Ollama offline")

    monkeypatch.setattr(vt, "review_with_llm", no_llm)

    good = vt.validate_prediction(_state(signals={"American English": 2.0}))
    assert good.approved and good.evidence_strength == "strong"
    assert good.refined_confidence <= 0.95
    assert good.llm_review_status.startswith("failed")

    weak = vt.validate_prediction(_state(confidence=0.3, margin=0.02, agreement=0.5,
                                         signals={"British English": 2.0}, speech=8))
    assert not weak.approved and weak.evidence_strength == "weak"
    assert weak.confidence_adjustment == "decrease"
    assert any(a.accent == "canada" for a in weak.alternative_hypotheses)
    assert "won" in weak.alternative_hypotheses[0].rationale


def test_critic_can_only_make_result_stricter(monkeypatch):
    import tools.validation_tools as vt
    from schemas.validation_schema import ValidationLLMReview

    monkeypatch.setattr(vt, "review_with_llm", lambda _: ValidationLLMReview(
        reviewer_verdict="reject", reasoning="Not convinced.",
        alternative_hypotheses=[{"accent": "made-up accent", "rationale": "x"}],
    ))
    result = vt.validate_prediction(_state())
    assert result.approved  # rules approved; critic cannot flip to reject...
    assert result.evidence_strength == "moderate"  # ...but lowers the strength
    assert all(a.accent != "made-up accent" for a in result.alternative_hypotheses)


# ----------------------------------------------------------------- Agent 6 + PDF + sessions

def test_report_markdown_and_pdf_without_llm(monkeypatch, tmp_path):
    import tools.reporting_tools as rt
    import tools.validation_tools as vt
    from tools.pdf_report import create_pdf_report

    monkeypatch.setattr(vt, "review_with_llm", lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(rt, "invoke_structured", lambda **_: (_ for _ in ()).throw(RuntimeError("offline")))

    state = _state()
    state.update({"run_id": "test_run", "video_title": "Demo", "audio_duration_seconds": 61})
    state["validation_result"] = vt.validate_prediction(state).model_dump()

    data = rt.generate_report(state)
    assert data["narrative"]["source"].startswith("template")
    for heading in ("## Video Summary", "## Accent Classification Summary", "## Validation Summary", "## Final Result"):
        assert heading in data["markdown"]
    assert data["narrative"]["key_findings"]

    pdf = create_pdf_report(data).read()
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_session_store_roundtrip(monkeypatch, tmp_path):
    import tools.session_store as ss

    monkeypatch.setattr(ss, "SESSIONS_DIR", tmp_path)
    ss.save_session({"run_id": "r1", "video_title": "T", "video_url": "https://youtu.be/x",
                     "transcription_segments": [{"start": 0, "end": 1, "words": [1, 2]}]})
    sessions = ss.list_sessions()
    assert sessions[0]["run_id"] == "r1"
    assert "words" not in ss.load_session("r1")["transcription_segments"][0]
    assert ss.delete_all_sessions() == 1


# ----------------------------------------------------------------- Workflow

def test_workflow_graph_structure():
    pytest.importorskip("faster_whisper")
    from graph.workflow import AGENT_STEPS, workflow

    nodes = set(workflow.get_graph().nodes)
    assert {node for node, _, _ in AGENT_STEPS} <= nodes

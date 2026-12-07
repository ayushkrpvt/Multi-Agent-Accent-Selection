"""
Agent 5 tools.

Design: the evidence checks and the confidence refinement are computed in
Python (exact, reproducible). The LLM acts as a critic: it reviews the
checks, writes the reasoning, gives its own verdict and proposes
alternative accents (restricted to the model's candidate list).

Why: llama3.2 (3B) used to invent evidence ("healthy score margin" when the
margin was tiny) and return wrong JSON shapes. Now the facts cannot be
invented and the output is schema-constrained.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    ACCENT_TO_VARIETY,
    MINIMUM_ACCENT_CONFIDENCE,
    MINIMUM_ACCENT_SCORE_MARGIN,
    MINIMUM_ACCENT_SPEECH_SECONDS,
    MINIMUM_SEGMENT_AGREEMENT,
    PROJECT_ROOT,
    RECOMMENDED_ACCENT_SPEECH_SECONDS,
    accent_display_name,
)
from schemas.validation_schema import (
    AccentHypothesis,
    ValidationCheck,
    ValidationLLMReview,
    ValidationResult,
)
from tools.ollama_tools import invoke_structured

logger = logging.getLogger(__name__)

PROMPT_PATH = PROJECT_ROOT / "prompts" / "validation_prompt.txt"


# =============================================================================
# Deterministic checks
# =============================================================================

def average_word_probability(segments: Optional[List[Dict[str, Any]]]) -> Optional[float]:
    probabilities = [
        float(word["probability"])
        for segment in segments or []
        for word in segment.get("words") or []
        if isinstance(word, dict) and word.get("probability") is not None
    ]
    if not probabilities:
        return None
    return sum(probabilities) / len(probabilities)


def run_checks(state: Dict[str, Any]) -> List[ValidationCheck]:
    accent = state.get("accent_classification") or {}
    linguistic = state.get("linguistic_analysis") or {}
    predicted = accent.get("predicted_accent")
    checks: List[ValidationCheck] = []

    # 1. Amount of speech
    speech = accent.get("speech_seconds") or state.get("audio_duration_seconds") or 0.0
    if speech >= RECOMMENDED_ACCENT_SPEECH_SECONDS:
        checks.append(ValidationCheck(
            name="Speech duration", result="pass",
            detail=f"{speech:.0f}s of speech (recommended ≥ {RECOMMENDED_ACCENT_SPEECH_SECONDS:.0f}s).",
        ))
    elif speech >= MINIMUM_ACCENT_SPEECH_SECONDS:
        checks.append(ValidationCheck(
            name="Speech duration", result="warning",
            detail=f"{speech:.0f}s of speech: enough, but below the recommended "
                   f"{RECOMMENDED_ACCENT_SPEECH_SECONDS:.0f}s.",
            confidence_factor=0.9,
        ))
    else:
        checks.append(ValidationCheck(
            name="Speech duration", result="fail",
            detail=f"Only {speech:.0f}s of speech (minimum {MINIMUM_ACCENT_SPEECH_SECONDS:.0f}s).",
            confidence_factor=0.6,
        ))

    # 2. Model confidence
    confidence = accent.get("confidence") or 0.0
    if confidence >= MINIMUM_ACCENT_CONFIDENCE:
        result, factor = "pass", 1.0
    elif confidence >= 0.4:
        result, factor = "warning", 1.0
    else:
        result, factor = "fail", 1.0
    checks.append(ValidationCheck(
        name="Model confidence", result=result,
        detail=f"Confidence {confidence:.0%} for {accent_display_name(predicted)} "
               f"(threshold {MINIMUM_ACCENT_CONFIDENCE:.0%}).",
        confidence_factor=factor,
    ))

    # 3. Margin over the runner-up
    margin = accent.get("probability_margin") or 0.0
    second = accent.get("second_prediction")
    if margin >= MINIMUM_ACCENT_SCORE_MARGIN:
        checks.append(ValidationCheck(
            name="Margin over runner-up", result="pass",
            detail=f"{margin:.0%} ahead of {accent_display_name(second)} "
                   f"(minimum {MINIMUM_ACCENT_SCORE_MARGIN:.0%}).",
        ))
    else:
        checks.append(ValidationCheck(
            name="Margin over runner-up", result="fail",
            detail=f"Only {margin:.0%} ahead of {accent_display_name(second)} "
                   f"(minimum {MINIMUM_ACCENT_SCORE_MARGIN:.0%}); the two are hard to separate.",
            confidence_factor=0.85,
        ))

    # 4. Segment consistency
    segments = accent.get("segment_analysis") or {}
    if segments.get("performed"):
        agreement = segments.get("agreement") or 0.0
        votes = segments.get("votes") or {}
        vote_text = ", ".join(f"{accent_display_name(k)} {v}" for k, v in votes.items())
        if agreement >= MINIMUM_SEGMENT_AGREEMENT:
            checks.append(ValidationCheck(
                name="Segment consistency", result="pass",
                detail=f"{agreement:.0%} of {segments.get('segments_analysed')} speech segments "
                       f"agree ({vote_text}).",
                confidence_factor=1.05 if agreement >= 0.8 else 1.0,
            ))
        else:
            checks.append(ValidationCheck(
                name="Segment consistency", result="fail",
                detail=f"Only {agreement:.0%} of {segments.get('segments_analysed')} speech segments "
                       f"agree ({vote_text}).",
                confidence_factor=0.75,
            ))
    else:
        checks.append(ValidationCheck(
            name="Segment consistency", result="not_available",
            detail="Too little speech to compare separate segments.",
        ))

    # 5. Linguistic agreement
    signals: Dict[str, float] = linguistic.get("variety_signals") or {}
    predicted_variety = ACCENT_TO_VARIETY.get(predicted or "")
    if not signals:
        checks.append(ValidationCheck(
            name="Linguistic agreement", result="not_available",
            detail="No variety-specific words or grammar were found in the transcript.",
        ))
    else:
        top_variety, top_score = next(iter(signals.items()))
        support = signals.get(predicted_variety or "", 0.0)
        if predicted_variety and top_variety == predicted_variety:
            checks.append(ValidationCheck(
                name="Linguistic agreement", result="pass",
                detail=f"Transcript clues point to {top_variety} (score {top_score}), "
                       f"consistent with the prediction.",
                confidence_factor=1.1 if top_score >= 1.0 else 1.0,
            ))
        elif top_score >= 1.0 and top_score > 2 * support:
            checks.append(ValidationCheck(
                name="Linguistic agreement", result="fail",
                detail=f"Transcript clues point to {top_variety} (score {top_score}) rather than "
                       f"{predicted_variety or accent_display_name(predicted)} (score {support}).",
                confidence_factor=0.85,
            ))
        else:
            checks.append(ValidationCheck(
                name="Linguistic agreement", result="warning",
                detail=f"Only weak transcript clues ({top_variety} {top_score}); "
                       "they neither confirm nor contradict the prediction.",
            ))

    # 6. Transcript quality (affects the linguistic evidence only)
    word_prob = average_word_probability(state.get("transcription_segments"))
    words = linguistic.get("word_count") or len(str(state.get("transcript") or "").split())
    if word_prob is None:
        checks.append(ValidationCheck(
            name="Transcript quality", result="not_available",
            detail=f"{words} words; word confidence not available.",
        ))
    elif word_prob >= 0.7 and words >= 50:
        checks.append(ValidationCheck(
            name="Transcript quality", result="pass",
            detail=f"{words} words, average recognition confidence {word_prob:.0%}.",
        ))
    else:
        checks.append(ValidationCheck(
            name="Transcript quality", result="warning",
            detail=f"{words} words, average recognition confidence {word_prob:.0%}; "
                   "linguistic clues are less reliable.",
        ))

    # 7. Did linguistic clues override the audio model?
    if accent.get("linguistic_changed_ranking"):
        checks.append(ValidationCheck(
            name="Audio vs combined ranking", result="warning",
            detail=f"The audio model alone ranked {accent_display_name(accent.get('audio_predicted_accent'))} "
                   "first; transcript clues changed the final ranking.",
            confidence_factor=0.9,
        ))

    return checks


def refine_confidence(original: float, checks: List[ValidationCheck]) -> float:
    refined = original
    for check in checks:
        refined *= check.confidence_factor
    return round(max(0.0, min(0.95, refined)), 4)


def rule_verdict(
    original: float,
    refined: float,
    checks: List[ValidationCheck],
) -> Tuple[bool, str, str]:
    """Returns (approved, confidence_adjustment, evidence_strength)."""

    fails = [c for c in checks if c.result == "fail"]
    critical = any(c.name == "Speech duration" and c.result == "fail" for c in checks)

    approved = refined >= MINIMUM_ACCENT_CONFIDENCE and not critical and len(fails) <= 1

    if refined > original + 0.02:
        adjustment = "increase"
    elif refined < original - 0.02:
        adjustment = "decrease"
    else:
        adjustment = "maintain"

    if refined >= 0.65 and not fails:
        strength = "strong"
    elif refined < 0.4 or len(fails) >= 2 or critical:
        strength = "weak"
    else:
        strength = "moderate"

    return approved, adjustment, strength


# =============================================================================
# LLM critic
# =============================================================================

def _candidates(accent: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "accent": p["accent"],
            "name": accent_display_name(p["accent"]),
            "confidence": p.get("combined_score", p.get("probability")),
        }
        for p in (accent.get("top_predictions") or [])[1:5]
    ]


def build_review_input(
    state: Dict[str, Any],
    checks: List[ValidationCheck],
    original: float,
    refined: float,
    approved: bool,
) -> Dict[str, Any]:
    accent = state.get("accent_classification") or {}
    linguistic = state.get("linguistic_analysis") or {}
    return {
        "predicted_accent": accent_display_name(accent.get("predicted_accent")),
        "original_confidence": round(original, 3),
        "refined_confidence": refined,
        "checks": [
            {"check": c.name, "result": c.result, "detail": c.detail} for c in checks
        ],
        "rule_based_decision": "approve" if approved else "reject",
        "candidate_alternatives": _candidates(accent),
        "segment_votes": (accent.get("segment_analysis") or {}).get("votes", {}),
        "linguistic_clues": [
            f"{i['indicator']} -> {i['associated_variety']} ({i['strength']})"
            for i in (linguistic.get("accent_indicators") or [])[:6]
        ] + [
            f"word '{m['term']}' -> {m['associated_variety']}"
            for m in (linguistic.get("lexicon_matches") or [])[:6]
        ],
    }


def review_with_llm(review_input: Dict[str, Any]) -> ValidationLLMReview:
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    user_prompt = (
        "Review this accent prediction and return the JSON object.\n\n"
        + json.dumps(review_input, indent=2, ensure_ascii=False)
    )
    return invoke_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=ValidationLLMReview,
        agent_name="Agent 5 (validation)",
    )


def _resolve_label(text: str, labels: List[str]) -> Optional[str]:
    lowered = str(text or "").lower().replace(" ", "")
    for label in labels:
        if label in lowered or accent_display_name(label).lower().replace(" ", "") in lowered:
            return label
    return None


def _alternative_rationale(label: str, accent: Dict[str, Any]) -> str:
    """Factual rationale built from the numbers (never from LLM text)."""

    by_label = {p["accent"]: p for p in accent.get("top_predictions") or []}
    p = by_label.get(label, {})
    parts = []
    combined = p.get("combined_score", p.get("probability"))
    if combined is not None:
        parts.append(f"confidence {combined:.0%}")
    if p.get("probability") is not None and p.get("combined_score") is not None \
            and abs(p["probability"] - p["combined_score"]) > 0.01:
        parts.append(f"audio model {p['probability']:.0%}")
    seg = accent.get("segment_analysis") or {}
    if seg.get("performed"):
        votes = (seg.get("votes") or {}).get(label, 0)
        parts.append(f"won {votes} of {seg.get('segments_analysed')} speech segments")
    if p.get("linguistic_support"):
        parts.append(f"linguistic support {p['linguistic_support']:.0%}")
    return ("Runner-up: " + ", ".join(parts) + ".") if parts else "Considered by the model."


def clean_alternatives(
    llm_alternatives: List[AccentHypothesis],
    accent: Dict[str, Any],
) -> List[AccentHypothesis]:
    """
    Alternatives = accents the LLM critic picked (only from the candidate
    list) + strong runners-up + accents that won any speech segment.
    Rationales are generated from the numbers so they are always correct.
    """

    predicted = accent.get("predicted_accent")
    candidates = [p["accent"] for p in (accent.get("top_predictions") or [])[1:5]]
    by_label = {p["accent"]: p for p in accent.get("top_predictions") or []}
    chosen: List[str] = []

    for alt in llm_alternatives:
        label = _resolve_label(alt.accent, candidates)
        if label and label != predicted and label not in chosen:
            chosen.append(label)

    top_conf = accent.get("confidence") or 0.0
    for label in candidates:
        p = by_label.get(label, {})
        conf = p.get("combined_score", p.get("probability", 0.0))
        if label not in chosen and conf >= max(0.1, 0.4 * top_conf):
            chosen.append(label)

    for label in ((accent.get("segment_analysis") or {}).get("votes") or {}):
        if label != predicted and label not in chosen:
            chosen.append(label)

    # Order by confidence, keep at most 3.
    chosen.sort(key=lambda lb: -(by_label.get(lb, {}).get("combined_score") or 0.0))
    return [
        AccentHypothesis(
            accent=label,
            display_name=accent_display_name(label),
            rationale=_alternative_rationale(label, accent),
        )
        for label in chosen[:3]
    ]


def fallback_reasoning(approved: bool, checks: List[ValidationCheck], refined: float) -> str:
    passed = [c.name.lower() for c in checks if c.result == "pass"]
    failed = [c.name.lower() for c in checks if c.result == "fail"]
    parts = [
        f"The prediction was {'approved' if approved else 'not approved'} with a refined "
        f"confidence of {refined:.0%}."
    ]
    if passed:
        parts.append("Passed checks: " + ", ".join(passed) + ".")
    if failed:
        parts.append("Failed checks: " + ", ".join(failed) + ".")
    return " ".join(parts)


def validate_prediction(state: Dict[str, Any]) -> ValidationResult:
    accent = state.get("accent_classification") or {}
    predicted = accent.get("predicted_accent")
    if not predicted:
        raise ValueError("No accent prediction to validate.")

    original = float(accent.get("confidence") or 0.0)
    checks = run_checks(state)
    refined = refine_confidence(original, checks)
    approved, adjustment, strength = rule_verdict(original, refined, checks)

    supporting = [c.detail for c in checks if c.result == "pass"]
    conflicting = [c.detail for c in checks if c.result in ("fail", "warning")]

    review_input = build_review_input(state, checks, original, refined, approved)

    try:
        review = review_with_llm(review_input)
        llm_status = "completed"
        reasoning = review.reasoning.strip()
        verdict = review.reviewer_verdict
        for concern in review.additional_concerns:
            if concern.strip() and concern not in conflicting:
                conflicting.append(f"Reviewer: {concern.strip()}")
        alternatives = clean_alternatives(review.alternative_hypotheses, accent)

        # The critic can make the result stricter, never more lenient.
        if verdict == "reject" and approved:
            strength = {"strong": "moderate", "moderate": "weak"}.get(strength, strength)
            conflicting.append(
                "Reviewer: the language-model critic did not agree with approving this "
                "prediction; evidence strength was lowered."
            )
    except Exception as exc:
        logger.warning("Agent 5 LLM review failed, using rule-based reasoning: %s", exc)
        llm_status = f"failed: {exc}"
        verdict = None
        reasoning = fallback_reasoning(approved, checks, refined)
        alternatives = clean_alternatives([], accent)

    return ValidationResult(
        agent="validation_agent",
        predicted_accent=predicted,
        predicted_accent_display=accent_display_name(predicted),
        approved=approved,
        confidence_adjustment=adjustment,
        evidence_strength=strength,
        original_confidence=round(original, 4),
        refined_confidence=refined,
        checks=checks,
        supporting_evidence=supporting,
        conflicting_evidence=conflicting,
        alternative_hypotheses=alternatives,
        reasoning=reasoning,
        reviewer_verdict=verdict,
        llm_review_status=llm_status,
    )

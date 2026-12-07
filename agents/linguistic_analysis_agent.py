from __future__ import annotations

import json
import logging
from typing import Any, Dict

from config.settings import (
    LINGUISTIC_ANALYSIS_AGENT_NAME,
    OLLAMA_MODEL_NAME,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_SKIPPED,
)
from schemas.linguistic_analysis_schema import LinguisticAnalysisResult
from tools.linguistic_analysis_tools import (
    LinguisticInputError,
    compute_variety_signals,
    ground_linguistic_analysis,
    invoke_linguistic_analysis,
    scan_regional_lexicon,
    validate_linguistic_input,
)

logger = logging.getLogger(__name__)


def create_empty_analysis(error_message: str, word_count: int = 0) -> Dict[str, Any]:
    """Consistent result shape when the LLM part is skipped or fails."""

    return {
        "agent": LINGUISTIC_ANALYSIS_AGENT_NAME,
        "model_provider": "ollama",
        "model_name": OLLAMA_MODEL_NAME,
        "transcript_source": "validated_agent_2_transcript",
        "word_count": word_count,
        "words_sent_to_llm": 0,
        "summary": "",
        "vocabulary_analysis": {"lexical_register": "unclear", "features": []},
        "grammar_analysis": {"sentence_complexity": "unclear", "features": []},
        "regional_phrases": [],
        "idioms": [],
        "discourse_features": [],
        "accent_indicators": [],
        "lexicon_matches": [],
        "variety_signals": {},
        "limitations": [error_message],
        "rejected_ungrounded_features": [],
        "llm_attempt_status": "failed",
        "classification_performed": False,
    }


def _output(result: Dict[str, Any], status: str, error: Any) -> Dict[str, Any]:
    return {
        "linguistic_analysis": result,
        "linguistic_analysis_status": status,
        "linguistic_analysis_error": error,
        "linguistic_model_provider": "ollama",
        "linguistic_model_name": OLLAMA_MODEL_NAME,
    }


def linguistic_analysis_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agent 3: Linguistic Analysis Agent

    Input: Agent 2's validated transcript.

    Steps:
        1. Deterministic scan for regional vocabulary (REGIONAL_LEXICON).
        2. Ollama extracts vocabulary, grammar, regional phrases, idioms,
           discourse features and accent indicators (structured output).
        3. Every feature is grounded: its quotation must appear in the
           transcript, and rule filters remove known model mistakes.
        4. Variety signals are computed (clue score per English variety).

    Agent 3 lists clues; it does NOT predict the accent.
    """

    try:
        transcript, word_count = validate_linguistic_input(state)
    except LinguisticInputError as exc:
        logger.warning("Agent 3 skipped: %s", exc)
        return _output(create_empty_analysis(str(exc)), STATUS_SKIPPED, str(exc))

    lexicon_matches = scan_regional_lexicon(transcript)

    try:
        llm_analysis, words_sent = invoke_linguistic_analysis(transcript)
        grounded = ground_linguistic_analysis(llm_analysis, transcript)
        llm_status = "completed"
    except Exception as exc:
        # The LLM part failed even after retries. Keep the deterministic
        # lexicon results so the workflow can continue.
        logger.exception("Agent 3 LLM analysis failed")
        message = f"LLM linguistic analysis failed: {exc}"
        result = create_empty_analysis(message, word_count)
        result["lexicon_matches"] = lexicon_matches
        result["variety_signals"] = compute_variety_signals([], lexicon_matches)
        result["summary"] = (
            "Only the deterministic regional-vocabulary scan is available "
            "because the language model did not return a usable analysis."
        )
        validated = LinguisticAnalysisResult.model_validate(result)
        return _output(validated.model_dump(), STATUS_COMPLETED, None)

    limitations = list(grounded.get("limitations", []))
    if words_sent < word_count:
        limitations.append(
            f"Only the first {words_sent} of {word_count} words were analysed by the "
            "language model; the regional-vocabulary scan used the full transcript."
        )
    if word_count < 60:
        limitations.append("The transcript is short, so few linguistic clues are available.")

    result = {
        "agent": LINGUISTIC_ANALYSIS_AGENT_NAME,
        "model_provider": "ollama",
        "model_name": OLLAMA_MODEL_NAME,
        "transcript_source": "validated_agent_2_transcript",
        "word_count": word_count,
        "words_sent_to_llm": words_sent,
        **grounded,
        "limitations": limitations,
        "lexicon_matches": lexicon_matches,
        "variety_signals": compute_variety_signals(
            grounded.get("accent_indicators", []),
            lexicon_matches,
        ),
        "llm_attempt_status": llm_status,
        "classification_performed": False,
    }

    try:
        validated = LinguisticAnalysisResult.model_validate(result)
    except Exception as exc:
        message = f"Linguistic Analysis Agent failed: {exc}"
        logger.exception(message)
        return _output(create_empty_analysis(message, word_count), STATUS_FAILED, message)

    logger.info(
        "Agent 3 completed. vocab=%s grammar=%s regional=%s idioms=%s "
        "discourse=%s indicators=%s lexicon=%s rejected=%s",
        len(validated.vocabulary_analysis.features),
        len(validated.grammar_analysis.features),
        len(validated.regional_phrases),
        len(validated.idioms),
        len(validated.discourse_features),
        len(validated.accent_indicators),
        len(validated.lexicon_matches),
        len(validated.rejected_ungrounded_features),
    )

    return _output(validated.model_dump(), STATUS_COMPLETED, None)


if __name__ == "__main__":
    sample_state: Dict[str, Any] = {
        "run_id": "test_youtube_001",
        "speech_to_text_status": "completed",
        "speech_detected": True,
        "transcript": (
            "It's so cold today. Yes, it's a bit chilly. It's 25 degrees. "
            "What would that be in England? Oh, minus something. But how did "
            "you know I was English? Well, I could tell by your accent. Oh."
        ),
    }

    print(json.dumps(linguistic_analysis_agent(sample_state), indent=2, ensure_ascii=False))

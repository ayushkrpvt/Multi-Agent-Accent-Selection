from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
from pydantic import ValidationError


# =============================================================================
# Project imports
# =============================================================================

from config.settings import (
    MINIMUM_LINGUISTIC_ANALYSIS_WORDS,
    PROJECT_ROOT,
    STATUS_COMPLETED,
)

from schemas.linguistic_analysis_schema import (
    LinguisticLLMResponse,
)

from tools.ollama_tools import (
    get_local_llm,
)


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# Prompt path
# =============================================================================

PROMPT_FILE_PATH = (
    PROJECT_ROOT
    / "prompts"
    / "linguistic_analysis_prompt.txt"
)


# =============================================================================
# Custom exceptions
# =============================================================================

class LinguisticInputError(ValueError):
    """
    Raised when Agent 2 did not provide usable input to Agent 3.

    This is treated as a skipped Agent 3 execution rather than a technical
    failure.
    """


class LinguisticModelError(RuntimeError):
    """
    Raised when Ollama cannot generate a usable structured result.
    """


# =============================================================================
# Prompt loading
# =============================================================================

def load_linguistic_prompt(
    transcript: str,
) -> str:
    """
    Load the Agent 3 prompt from the text file and insert the transcript.

    The text file must contain the exact placeholder:

        {transcript}

    str.replace() is used instead of str.format() because the prompt contains
    JSON braces that must remain unchanged.
    """

    if not PROMPT_FILE_PATH.is_file():
        raise FileNotFoundError(
            "Agent 3 prompt file was not found:\n"
            f"{PROMPT_FILE_PATH}"
        )

    prompt_template = PROMPT_FILE_PATH.read_text(
        encoding="utf-8"
    )

    if "{transcript}" not in prompt_template:
        raise ValueError(
            "The Agent 3 prompt file must contain the "
            "{transcript} placeholder."
        )

    return prompt_template.replace(
        "{transcript}",
        transcript,
    )


# =============================================================================
# Input utilities
# =============================================================================

def normalize_whitespace(
    text: str,
) -> str:
    """
    Replace repeated whitespace with a single space.

    The wording and punctuation are otherwise preserved.
    """

    return " ".join(
        str(text).split()
    )


def count_words(
    text: str,
) -> int:
    """
    Count transcript words.

    This count is used only for minimum-input validation. It does not derive
    vocabulary, grammar, idiom, regional, or accent conclusions.
    """

    words = re.findall(
        r"\b[\w]+(?:['’][\w]+)?\b",
        text,
        flags=re.UNICODE,
    )

    return len(words)


def validate_linguistic_input(
    state: Dict[str, Any],
) -> Tuple[str, int]:
    """
    Validate Agent 2 workflow output before Agent 3 runs.

    This function performs only basic workflow validation:

    1. Agent 2 must have completed.
    2. Reliable speech must have been detected.
    3. The transcript must not be empty.
    4. The transcript must meet the configured minimum word count.

    It does not validate linguistic features or conclusions.

    Returns:
        A tuple containing:
            - normalized transcript
            - transcript word count

    Raises:
        LinguisticInputError:
            When Agent 2 did not provide usable input.
    """

    speech_status = state.get(
        "speech_to_text_status"
    )

    if speech_status != STATUS_COMPLETED:
        raise LinguisticInputError(
            "Linguistic analysis requires "
            "speech_to_text_status='completed'. "
            f"Received: {speech_status!r}"
        )

    if state.get("speech_detected") is False:
        raise LinguisticInputError(
            "Linguistic analysis cannot continue because "
            "Agent 2 did not detect reliable speech."
        )

    transcript = normalize_whitespace(
        str(state.get("transcript") or "")
    )

    if not transcript:
        raise LinguisticInputError(
            "Linguistic analysis cannot continue because "
            "the Agent 2 transcript is empty."
        )

    word_count = count_words(transcript)

    if word_count < MINIMUM_LINGUISTIC_ANALYSIS_WORDS:
        raise LinguisticInputError(
            "The transcript is too short for meaningful "
            "linguistic analysis. "
            f"Received {word_count} words; at least "
            f"{MINIMUM_LINGUISTIC_ANALYSIS_WORDS} words "
            "are required."
        )

    return transcript, word_count


def ground_linguistic_analysis(
    analysis: LinguisticLLMResponse,
    transcript: str,
) -> Dict[str, Any]:
    """Keep only linguistic features quoted exactly from the transcript."""

    grounded = analysis.model_dump()
    rejected: List[Dict[str, str]] = []
    feature_categories = {
        "vocabulary_analysis": "vocabulary",
        "grammar_analysis": "grammar",
        "regional_phrases": "regional_phrase",
        "idioms": "idiom",
        "discourse_features": "discourse",
    }

    for field, category in feature_categories.items():
        if field in ("vocabulary_analysis", "grammar_analysis"):
            features = grounded[field]["features"]
        else:
            features = grounded[field]

        supported_features = []
        for feature in features:
            if feature["evidence"] in transcript:
                supported_features.append(feature)
            else:
                rejected.append(
                    {
                        "category": category,
                        "feature_name": feature["feature_name"],
                        "evidence": feature["evidence"],
                        "reason": (
                            "Evidence was not found as an exact "
                            "quotation in the transcript."
                        ),
                    }
                )

        if field in ("vocabulary_analysis", "grammar_analysis"):
            grounded[field]["features"] = supported_features
        else:
            grounded[field] = supported_features

    grounded["rejected_ungrounded_features"] = rejected
    return grounded


# =============================================================================
# LangChain response extraction
# =============================================================================

def extract_response_content(
    response: Any,
) -> str:
    """
    Extract textual content from a LangChain chat-model response.

    Ollama responses normally expose content through response.content, but
    this function also handles dictionaries and content-block lists.
    """

    content = getattr(
        response,
        "content",
        response,
    )

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, dict):
        return json.dumps(
            content,
            ensure_ascii=False,
        )

    if isinstance(content, list):
        text_parts: List[str] = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):
                item_text = item.get("text")

                if item_text:
                    text_parts.append(
                        str(item_text)
                    )

        return "\n".join(
            text_parts
        ).strip()

    return str(content).strip()


# =============================================================================
# JSON response parsing
# =============================================================================

def remove_json_code_fence(
    response_text: str,
) -> str:
    """
    Remove an accidental Markdown JSON code fence.

    Examples handled:

        ```json
        {"summary": "..."}
        ```

        ```
        {"summary": "..."}
        ```
    """

    cleaned = response_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    return cleaned.strip()


def parse_json_response(
    response_text: str,
    provider_name: str,
) -> Dict[str, Any]:
    """
    Parse one JSON object from a model response.

    The expected response is pure JSON. As a fallback, the function extracts
    the text between the first opening brace and final closing brace.

    This is output-format handling, not semantic validation.
    """

    cleaned = remove_json_code_fence(
        response_text
    )

    try:
        parsed = json.loads(cleaned)

    except json.JSONDecodeError:
        start_index = cleaned.find("{")
        end_index = cleaned.rfind("}")

        if (
            start_index == -1
            or end_index == -1
            or end_index <= start_index
        ):
            raise LinguisticModelError(
                f"{provider_name} did not return a valid JSON object."
            )

        candidate = cleaned[
            start_index:end_index + 1
        ]

        try:
            parsed = json.loads(candidate)

        except json.JSONDecodeError as exc:
            raise LinguisticModelError(
                f"{provider_name} returned malformed JSON: {exc}"
            ) from exc

    if not isinstance(parsed, dict):
        raise LinguisticModelError(
            f"{provider_name} must return one JSON object."
        )

    return parsed


def remove_features_without_evidence(
    parsed_response: Dict[str, Any],
) -> int:
    """Drop model-generated features that contain no usable quote."""

    feature_fields = {
        "vocabulary_analysis": "features",
        "grammar_analysis": "features",
        "regional_phrases": None,
        "idioms": None,
        "discourse_features": None,
    }
    omitted_count = 0

    for field, nested_field in feature_fields.items():
        if nested_field is None:
            features = parsed_response.get(field)
        else:
            analysis = parsed_response.get(field)
            features = (
                analysis.get(nested_field)
                if isinstance(analysis, dict)
                else None
            )

        if not isinstance(features, list):
            continue

        valid_features = []
        for feature in features:
            if isinstance(feature, dict):
                evidence = feature.get("evidence")
                if (
                    not isinstance(evidence, str)
                    or not evidence.strip()
                ):
                    omitted_count += 1
                    continue

            valid_features.append(feature)

        if nested_field is None:
            parsed_response[field] = valid_features
        elif isinstance(parsed_response.get(field), dict):
            parsed_response[field][nested_field] = valid_features

    if omitted_count:
        limitations = parsed_response.get("limitations")
        if isinstance(limitations, list):
            limitations.append(
                f"{omitted_count} linguistic feature(s) were omitted "
                "because they had no non-empty evidence quote."
            )

    return omitted_count


# =============================================================================
# Ollama linguistic analysis
# =============================================================================

def invoke_linguistic_analysis(
    transcript: str,
) -> LinguisticLLMResponse:
    """
    Analyze transcript using the configured Ollama model.
    """

    prompt = load_linguistic_prompt(
        transcript=transcript
    )

    try:
        response = get_local_llm().bind(
            format="json"
        ).invoke(
            prompt,
        )
        response_text = extract_response_content(
            response
        )

    except Exception as exc:
        raise LinguisticModelError(
            "Ollama linguistic analysis failed: "
            f"{exc}"
        ) from exc

    parsed_response = parse_json_response(
        response_text=response_text,
        provider_name="Ollama",
    )

    # --------------------------------------------------
    # Repair commonly omitted fields
    # --------------------------------------------------

    parsed_response.setdefault(
        "summary",
        ""
    )

    parsed_response.setdefault(
        "vocabulary_analysis",
        {}
    )

    parsed_response.setdefault(
        "grammar_analysis",
        {}
    )

    parsed_response.setdefault(
        "regional_phrases",
        []
    )

    parsed_response.setdefault(
        "idioms",
        []
    )

    parsed_response.setdefault(
        "discourse_features",
        []
    )

    parsed_response.setdefault(
        "limitations",
        []
    )

    parsed_response[
        "vocabulary_analysis"
    ].setdefault(
        "lexical_register",
        "unclear",
    )

    parsed_response[
        "vocabulary_analysis"
    ].setdefault(
        "features",
        [],
    )

    parsed_response[
        "grammar_analysis"
    ].setdefault(
        "sentence_complexity",
        "unclear",
    )

    parsed_response[
        "grammar_analysis"
    ].setdefault(
        "features",
        [],
    )

    lexical_register = parsed_response[
        "vocabulary_analysis"
    ].get(
        "lexical_register"
    )
    if isinstance(lexical_register, str):
        lowered = lexical_register.lower()
        if "|" in lowered or "," in lowered:
            normalized_register = "mixed"
        elif "informal" in lowered:
            normalized_register = "informal"
        elif "formal" in lowered:
            normalized_register = "formal"
        elif "neutral" in lowered:
            normalized_register = "neutral"
        else:
            normalized_register = "unclear"
        parsed_response[
            "vocabulary_analysis"
        ][
            "lexical_register"
        ] = normalized_register

    sentence_complexity = parsed_response[
        "grammar_analysis"
    ].get(
        "sentence_complexity"
    )
    if isinstance(sentence_complexity, str):
        lowered = sentence_complexity.lower()
        if "|" in lowered or "," in lowered:
            normalized_complexity = "mixed"
        elif "simple" in lowered:
            normalized_complexity = "simple"
        elif "moderate" in lowered:
            normalized_complexity = "moderate"
        elif "complex" in lowered:
            normalized_complexity = "complex"
        else:
            normalized_complexity = "unclear"
        parsed_response[
            "grammar_analysis"
        ][
            "sentence_complexity"
        ] = normalized_complexity

    remove_features_without_evidence(
        parsed_response
    )

    try:
        return (
            LinguisticLLMResponse
            .model_validate(
                parsed_response
            )
        )

    except ValidationError as exc:
        raise LinguisticModelError(
            "Ollama response did not match "
            f"Agent 3 schema: {exc}"
        ) from exc


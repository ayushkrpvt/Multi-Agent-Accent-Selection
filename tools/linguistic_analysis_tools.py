"""
Agent 3 tools: input validation, the Ollama call, grounding and the
deterministic regional-lexicon scan.

Why Agent 3 used to fail sometimes:
  * OLLAMA_NUM_CTX was 2048 tokens, smaller than the prompt + transcript,
    so Ollama silently cut off the beginning of the prompt (the rules).
  * Output was only "format=json", so llama3.2 could still return wrong
    field names, combined enum values, objects instead of lists, etc.
  * Evidence had to match the transcript exactly (case, punctuation),
    so many correct features were rejected.

Fixes:
  * Bigger context (settings) and a much shorter prompt.
  * Ollama structured outputs: the Pydantic schema is sent as the format.
  * A repair step plus automatic retry with the validation error.
  * Fuzzy grounding (case/punctuation-insensitive) and rule filters for
    the mistakes small models make most often.
  * A deterministic lexicon scan that does not depend on the LLM at all.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    AMBIGUOUS_LEXICON_TERMS,
    MAXIMUM_LINGUISTIC_LLM_WORDS,
    MINIMUM_LINGUISTIC_ANALYSIS_WORDS,
    PROJECT_ROOT,
    REGIONAL_LEXICON,
    STATUS_COMPLETED,
)
from schemas.linguistic_analysis_schema import (
    FEATURE_LIST_LIMIT,
    LinguisticLLMResponse,
)
from tools.ollama_tools import invoke_structured

logger = logging.getLogger(__name__)

PROMPT_FILE_PATH = PROJECT_ROOT / "prompts" / "linguistic_analysis_prompt.txt"

FEATURE_FIELDS = {
    "vocabulary_analysis": "vocabulary",
    "grammar_analysis": "grammar",
    "regional_phrases": "regional_phrase",
    "idioms": "idiom",
    "discourse_features": "discourse",
    "accent_indicators": "accent_indicator",
}

VARIETIES = [
    "American English",
    "British English",
    "Indian English",
    "Australian English",
    "Canadian English",
    "Irish English",
    "New Zealand English",
    "South African English",
    "Other or unclear",
]

STRENGTH_WEIGHTS = {"strong": 1.0, "moderate": 0.6, "weak": 0.3}

# Generic names that small models copy from templates.
PLACEHOLDER_NAMES = {
    "regional phrase",
    "idiom",
    "idiom or conventional expression",
    "discourse feature",
    "feature",
    "short feature name",
    "vocabulary feature",
    "grammar feature",
    "linguistic feature",
}

PLACE_OR_IDENTITY_WORDS = {
    "england", "english", "britain", "british", "uk", "america", "american",
    "usa", "us", "india", "indian", "australia", "australian", "canada",
    "canadian", "ireland", "irish", "scotland", "scottish", "wales", "welsh",
    "zealand", "africa", "african", "london", "accent", "accents", "country",
}


# =============================================================================
# Exceptions
# =============================================================================

class LinguisticInputError(ValueError):
    """Agent 2 did not provide usable input. Agent 3 is skipped."""


class LinguisticModelError(RuntimeError):
    """Ollama could not produce a usable structured result."""


# =============================================================================
# Input utilities
# =============================================================================

def normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’]\w+)?\b", text, flags=re.UNICODE))


def validate_linguistic_input(state: Dict[str, Any]) -> Tuple[str, int]:
    """
    Check that Agent 2 completed and produced enough words.

    Returns (normalized transcript, word count).
    """

    speech_status = state.get("speech_to_text_status")

    if speech_status != STATUS_COMPLETED:
        raise LinguisticInputError(
            "Linguistic analysis requires speech_to_text_status='completed'. "
            f"Received: {speech_status!r}"
        )

    if state.get("speech_detected") is False:
        raise LinguisticInputError(
            "Linguistic analysis cannot continue because Agent 2 did not "
            "detect reliable speech."
        )

    transcript = normalize_whitespace(str(state.get("transcript") or ""))

    if not transcript:
        raise LinguisticInputError(
            "Linguistic analysis cannot continue because the transcript is empty."
        )

    word_count = count_words(transcript)

    if word_count < MINIMUM_LINGUISTIC_ANALYSIS_WORDS:
        raise LinguisticInputError(
            "The transcript is too short for meaningful linguistic analysis. "
            f"Received {word_count} words; at least "
            f"{MINIMUM_LINGUISTIC_ANALYSIS_WORDS} words are required."
        )

    return transcript, word_count


def truncate_for_llm(transcript: str, max_words: int = MAXIMUM_LINGUISTIC_LLM_WORDS) -> str:
    words = transcript.split()
    if len(words) <= max_words:
        return transcript
    return " ".join(words[:max_words])


# =============================================================================
# Prompt
# =============================================================================

def load_system_prompt() -> str:
    if not PROMPT_FILE_PATH.is_file():
        raise FileNotFoundError(f"Agent 3 prompt file was not found: {PROMPT_FILE_PATH}")
    return PROMPT_FILE_PATH.read_text(encoding="utf-8").strip()


def build_user_prompt(transcript: str, truncated: bool) -> str:
    note = (
        "\n(Only the first part of a longer transcript is shown.)"
        if truncated
        else ""
    )
    return (
        "Analyse this transcript and return the JSON object."
        f"{note}\n\n"
        "--- TRANSCRIPT START ---\n"
        f"{transcript}\n"
        "--- TRANSCRIPT END ---"
    )


# =============================================================================
# Repair of the raw LLM dict (before Pydantic validation)
# =============================================================================

def _normalize_choice(value: Any, choices: List[str], combined: str, default: str) -> str:
    if not isinstance(value, str):
        return default
    lowered = value.strip().lower()
    if any(sep in lowered for sep in ("|", ",", "/", " and ", " or ")):
        return combined
    if lowered in choices:
        return lowered
    # "informal" contains "formal": check longer names first.
    for choice in sorted(choices, key=len, reverse=True):
        if choice in lowered:
            return choice
    return default


VARIETY_KEYWORDS = [
    ("American English", ("americ", "usa", "u.s", "united states")),
    ("British English", ("brit", "england", "english (uk)", "uk", "scot", "wales", "welsh")),
    ("Indian English", ("india",)),
    ("Australian English", ("austral", "aussie")),
    ("Canadian English", ("canad",)),
    ("Irish English", ("irish", "ireland")),
    ("New Zealand English", ("zealand", "kiwi")),
    ("South African English", ("south africa",)),
]


def _normalize_variety(value: Any) -> str:
    text = str(value or "").lower()
    words = set(re.findall(r"[a-z.]+", text))
    for variety, keywords in VARIETY_KEYWORDS:
        for keyword in keywords:
            if (len(keyword) <= 3 and keyword in words) or (len(keyword) > 3 and keyword in text):
                return variety
    return "Other or unclear"


def _coerce_feature(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, str):
        return None
    if not isinstance(item, dict):
        return None
    return item


def _coerce_feature_list(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    return [f for f in (_coerce_feature(v) for v in value) if f is not None]


def repair_llm_response(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fix the mistakes small models make most often so that validation
    does not fail for cosmetic reasons.
    """

    allowed = set(LinguisticLLMResponse.model_fields)
    parsed = {k: v for k, v in parsed.items() if k in allowed}

    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        parsed["summary"] = "No summary was provided by the model."

    for section, key, choices, combined in (
        ("vocabulary_analysis", "lexical_register",
         ["formal", "informal", "mixed", "neutral", "unclear"], "mixed"),
        ("grammar_analysis", "sentence_complexity",
         ["simple", "moderate", "complex", "mixed", "unclear"], "mixed"),
    ):
        block = parsed.get(section)
        if isinstance(block, list):
            block = {"features": block}
        if not isinstance(block, dict):
            block = {}
        block = {k: v for k, v in block.items() if k in (key, "features")}
        block[key] = _normalize_choice(block.get(key), choices, combined, "unclear")
        block["features"] = _coerce_feature_list(block.get("features"))
        parsed[section] = block

    for field in ("regional_phrases", "idioms", "discourse_features", "accent_indicators"):
        parsed[field] = _coerce_feature_list(parsed.get(field))

    feature_keys = {"feature_name", "evidence", "explanation"}

    def fix_feature(feature: Dict[str, Any]) -> Dict[str, Any]:
        feature = {k: v for k, v in feature.items() if k in feature_keys}
        for key in feature_keys:
            if not isinstance(feature.get(key), str):
                feature[key] = str(feature.get(key) or "").strip()
        if not feature["explanation"]:
            feature["explanation"] = "No explanation provided."
        if not feature["feature_name"]:
            feature["feature_name"] = "Unnamed feature"
        return feature

    for section in ("vocabulary_analysis", "grammar_analysis"):
        parsed[section]["features"] = [
            fix_feature(f) for f in parsed[section]["features"]
        ][:FEATURE_LIST_LIMIT]

    for field in ("regional_phrases", "idioms", "discourse_features"):
        parsed[field] = [fix_feature(f) for f in parsed[field]][:FEATURE_LIST_LIMIT]

    indicators = []
    for item in parsed["accent_indicators"]:
        indicator = {
            "indicator": str(item.get("indicator") or item.get("feature_name") or "").strip()
            or "Unnamed indicator",
            "evidence": str(item.get("evidence") or "").strip(),
            "associated_variety": _normalize_variety(
                item.get("associated_variety") or item.get("variety")
            ),
            "strength": _normalize_choice(
                item.get("strength"), ["strong", "moderate", "weak"], "weak", "weak"
            ),
            "explanation": str(item.get("explanation") or "").strip()
            or "No explanation provided.",
        }
        indicators.append(indicator)
    parsed["accent_indicators"] = indicators[:FEATURE_LIST_LIMIT]

    limitations = parsed.get("limitations")
    if isinstance(limitations, str):
        limitations = [limitations]
    if not isinstance(limitations, list):
        limitations = []
    parsed["limitations"] = [str(x) for x in limitations if str(x).strip()][:4]

    return parsed


# =============================================================================
# Grounding and rule filters
# =============================================================================

def _norm(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w' ]+", " ", text)
    return " ".join(text.split())


def evidence_in_transcript(evidence: str, transcript: str) -> bool:
    """Case- and punctuation-insensitive containment check."""

    ev = _norm(evidence)
    return bool(ev) and ev in _norm(transcript)


def _is_only_place_reference(evidence: str, name: str) -> bool:
    """True when the 'regional' evidence is just a place/identity mention."""

    words = set(_norm(evidence).split())
    return bool(words & PLACE_OR_IDENTITY_WORDS) and not any(
        marker in _norm(name) for marker in ("preposition", "usage", "word", "term")
    )


def ground_linguistic_analysis(
    analysis: LinguisticLLMResponse,
    transcript: str,
) -> Dict[str, Any]:
    """
    Keep only features whose evidence is found in the transcript and that
    pass simple rule checks. Removed items are listed with a reason.
    """

    grounded = analysis.model_dump()
    rejected: List[Dict[str, str]] = []
    seen_evidence: Dict[str, str] = {}

    for field, category in FEATURE_FIELDS.items():
        if field in ("vocabulary_analysis", "grammar_analysis"):
            features = grounded[field]["features"]
        else:
            features = grounded[field]

        kept = []
        for feature in features:
            name = feature.get("feature_name") or feature.get("indicator") or ""
            evidence = feature.get("evidence", "")
            reason = None

            if not evidence.strip():
                reason = "No evidence quotation."
            elif not evidence_in_transcript(evidence, transcript):
                reason = "Evidence was not found in the transcript."
            elif len(evidence.split()) > 18:
                reason = "Evidence quotation is too long to be specific."
            elif category in ("regional_phrase", "accent_indicator") and _is_only_place_reference(
                evidence, name
            ):
                reason = (
                    "Mentioning a place, nationality or accent is not a "
                    "linguistic clue about the speaker."
                )
            elif category == "regional_phrase" and _norm(name) in PLACEHOLDER_NAMES:
                reason = "Generic feature name copied from the template."
            elif (
                category == "accent_indicator"
                and feature.get("associated_variety") == "Other or unclear"
            ):
                reason = "Indicator is not associated with a specific variety."

            key = f"{category}:{_norm(evidence)}"
            if reason is None and key in seen_evidence:
                reason = "Duplicate of another feature in the same category."

            if reason:
                rejected.append(
                    {
                        "category": category,
                        "feature_name": name or "(unnamed)",
                        "evidence": evidence,
                        "reason": reason,
                    }
                )
                continue

            seen_evidence[key] = name
            if category != "accent_indicator" and _norm(name) in PLACEHOLDER_NAMES:
                # Keep the feature but give it a more useful name.
                feature["feature_name"] = f"{category.replace('_', ' ').title()}: '{evidence[:40]}'"
            kept.append(feature)

        if field in ("vocabulary_analysis", "grammar_analysis"):
            grounded[field]["features"] = kept
        else:
            grounded[field] = kept

    grounded["accent_indicators"] = correct_indicator_varieties(grounded["accent_indicators"])

    grounded["limitations"] = [
        item for item in grounded.get("limitations", [])
        if "limitation of transcript-only" not in item.lower()
    ]
    grounded["rejected_ungrounded_features"] = rejected
    return grounded


# =============================================================================
# Deterministic regional lexicon scan
# =============================================================================

def scan_regional_lexicon(transcript: str) -> List[Dict[str, Any]]:
    """
    Find REGIONAL_LEXICON terms in the full transcript (whole-word match).

    Multi-word or distinctive terms get weight 1.0; ambiguous everyday
    words ("line", "mate", "grand" ...) get weight 0.2.
    """

    normalized = _norm(transcript)
    matches: List[Dict[str, Any]] = []

    for variety, terms in REGIONAL_LEXICON.items():
        for term in sorted(terms):
            pattern = r"\b" + re.escape(_norm(term)) + r"\b"
            found = re.search(pattern, normalized)
            if not found:
                continue
            start = max(0, found.start() - 30)
            end = min(len(normalized), found.end() + 30)
            ambiguous = term in AMBIGUOUS_LEXICON_TERMS
            matches.append(
                {
                    "term": term,
                    "associated_variety": variety,
                    "evidence": "..." + normalized[start:end].strip() + "...",
                    "ambiguous": ambiguous,
                    "weight": 0.2 if ambiguous else 1.0,
                }
            )

    return matches


def correct_indicator_varieties(indicators: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    If an indicator quotes a non-ambiguous REGIONAL_LEXICON term, the
    lexicon's variety wins over the LLM's guess (small models sometimes
    mislabel well-known terms, e.g. 'prepone' as British English).
    """

    for indicator in indicators:
        evidence = _norm(indicator.get("evidence", ""))
        for variety, terms in REGIONAL_LEXICON.items():
            for term in terms:
                if term in AMBIGUOUS_LEXICON_TERMS:
                    continue
                if re.search(r"\b" + re.escape(_norm(term)) + r"\b", evidence):
                    if indicator.get("associated_variety") != variety:
                        indicator["explanation"] = (
                            f"{indicator.get('explanation', '')} "
                            f"(Variety corrected to {variety} using the regional lexicon.)"
                        ).strip()
                        indicator["associated_variety"] = variety
                        indicator["strength"] = "strong"
    return indicators


def compute_variety_signals(
    indicators: List[Dict[str, Any]],
    lexicon_matches: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Weighted clue score per English variety (higher = more clues)."""

    scores: Dict[str, float] = {}

    for indicator in indicators:
        variety = indicator.get("associated_variety")
        if not variety or variety == "Other or unclear":
            continue
        weight = STRENGTH_WEIGHTS.get(indicator.get("strength", "weak"), 0.3)
        scores[variety] = scores.get(variety, 0.0) + weight

    for match in lexicon_matches:
        variety = match["associated_variety"]
        scores[variety] = scores.get(variety, 0.0) + float(match["weight"])

    return {
        variety: round(score, 2)
        for variety, score in sorted(scores.items(), key=lambda kv: -kv[1])
    }


# =============================================================================
# Ollama linguistic analysis
# =============================================================================

def invoke_linguistic_analysis(transcript: str) -> Tuple[LinguisticLLMResponse, int]:
    """
    Run the LLM analysis. Returns (validated response, words sent).
    """

    llm_transcript = truncate_for_llm(transcript)
    words_sent = count_words(llm_transcript)

    try:
        response = invoke_structured(
            system_prompt=load_system_prompt(),
            user_prompt=build_user_prompt(
                llm_transcript,
                truncated=len(llm_transcript) < len(transcript),
            ),
            schema=LinguisticLLMResponse,
            repair=repair_llm_response,
            agent_name="Agent 3 (linguistic analysis)",
        )
    except Exception as exc:
        raise LinguisticModelError(str(exc)) from exc

    return response, words_sent

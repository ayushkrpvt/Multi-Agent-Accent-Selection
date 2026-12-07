from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field

EnglishVariety = Literal[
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

FEATURE_LIST_LIMIT = 6


class LinguisticFeature(BaseModel):
    """
    One linguistic feature supported by evidence from the transcript.
    """

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(
        min_length=1,
        description="Specific name of the feature, e.g. 'Tag question'.",
    )

    evidence: str = Field(
        min_length=1,
        description="Short exact quotation (2-12 words) copied from the transcript.",
    )

    explanation: str = Field(
        min_length=1,
        description="One sentence explaining what the quotation shows.",
    )


class AccentIndicator(BaseModel):
    """
    A word, phrase or construction typically associated with a variety
    of English. It is a clue, not proof of the speaker's accent.
    """

    model_config = ConfigDict(extra="forbid")

    indicator: str = Field(
        min_length=1,
        description="Name of the clue, e.g. 'Present progressive for habits'.",
    )

    evidence: str = Field(
        min_length=1,
        description="Short exact quotation copied from the transcript.",
    )

    associated_variety: EnglishVariety

    strength: Literal["strong", "moderate", "weak"] = Field(
        description=(
            "strong = typical of mainly this variety; moderate = more common "
            "in it; weak = only slightly more common."
        ),
    )

    explanation: str = Field(min_length=1)


class VocabularyAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lexical_register: Literal[
        "formal",
        "informal",
        "mixed",
        "neutral",
        "unclear",
    ] = "unclear"

    features: List[LinguisticFeature] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )


class GrammarAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentence_complexity: Literal[
        "simple",
        "moderate",
        "complex",
        "mixed",
        "unclear",
    ] = "unclear"

    features: List[LinguisticFeature] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )


class LinguisticLLMResponse(BaseModel):
    """
    Structured response expected directly from the LLM.
    This schema is also sent to Ollama to constrain its output.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        min_length=1,
        description="2-3 sentences describing the speaker's language use.",
    )

    vocabulary_analysis: VocabularyAnalysis

    grammar_analysis: GrammarAnalysis

    regional_phrases: List[LinguisticFeature] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )

    idioms: List[LinguisticFeature] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )

    discourse_features: List[LinguisticFeature] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )

    accent_indicators: List[AccentIndicator] = Field(
        default_factory=list,
        max_length=FEATURE_LIST_LIMIT,
    )

    limitations: List[str] = Field(
        default_factory=list,
        max_length=4,
    )


class RejectedFeature(BaseModel):
    """
    A feature removed because its evidence could not be validated
    against the transcript or it broke a rule.
    """

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "vocabulary",
        "grammar",
        "regional_phrase",
        "idiom",
        "discourse",
        "accent_indicator",
    ]

    feature_name: str

    evidence: str

    reason: str


class LexiconMatch(BaseModel):
    """
    A deterministic match against REGIONAL_LEXICON in config/settings.py.
    """

    model_config = ConfigDict(extra="forbid")

    term: str

    associated_variety: str

    evidence: str

    ambiguous: bool

    weight: float


class LinguisticAnalysisResult(BaseModel):
    """
    Final validated result returned by Agent 3.
    """

    model_config = ConfigDict(extra="forbid")

    agent: str = "linguistic_analysis_agent"

    model_provider: str = "ollama"

    model_name: str

    transcript_source: str = "validated_agent_2_transcript"

    word_count: int = Field(ge=0)

    words_sent_to_llm: int = Field(default=0, ge=0)

    summary: str = ""

    vocabulary_analysis: VocabularyAnalysis

    grammar_analysis: GrammarAnalysis

    regional_phrases: List[LinguisticFeature] = Field(default_factory=list)

    idioms: List[LinguisticFeature] = Field(default_factory=list)

    discourse_features: List[LinguisticFeature] = Field(default_factory=list)

    accent_indicators: List[AccentIndicator] = Field(default_factory=list)

    lexicon_matches: List[LexiconMatch] = Field(default_factory=list)

    # Weighted sum of clues per English variety (LLM indicators + lexicon).
    variety_signals: Dict[str, float] = Field(default_factory=dict)

    limitations: List[str] = Field(default_factory=list)

    rejected_ungrounded_features: List[RejectedFeature] = Field(
        default_factory=list,
    )

    llm_attempt_status: str = "completed"

    classification_performed: bool = False

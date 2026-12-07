from __future__ import annotations
from typing import List, Literal
from pydantic import BaseModel, ConfigDict, Field

class LinguisticFeature(BaseModel):
    """
    One linguistic feature supported by evidence from the transcript.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    feature_name: str = Field(
        min_length=1,
        description=(
            "A short, neutral name for the feature."
        ),
    )

    evidence: str = Field(
        min_length=1,
        description=(
            "An exact continuous quotation copied "
            "from the transcript."
        ),
    )

    explanation: str = Field(
        min_length=1,
        description=(
            "A neutral explanation of what the "
            "evidence demonstrates."
        ),
    )


class VocabularyAnalysis(BaseModel):
    """
    Vocabulary and lexical features found in the transcript.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    lexical_register: Literal[
        "formal",
        "informal",
        "mixed",
        "neutral",
        "unclear",
    ] = "unclear"

    features: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )


class GrammarAnalysis(BaseModel):
    """
    Grammatical features found in the transcript.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    sentence_complexity: Literal[
        "simple",
        "moderate",
        "complex",
        "mixed",
        "unclear",
    ] = "unclear"

    features: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )


class LinguisticLLMResponse(BaseModel):
    """
    Structured response expected directly from the LLM.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    summary: str = Field(
        min_length=1,
    )

    vocabulary_analysis: VocabularyAnalysis

    grammar_analysis: GrammarAnalysis

    regional_phrases: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    idioms: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    discourse_features: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    limitations: List[str] = Field(
        default_factory=list,
    )


class RejectedFeature(BaseModel):
    """
    A feature removed because its evidence could
    not be validated against the transcript.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    category: Literal[
        "vocabulary",
        "grammar",
        "regional_phrase",
        "idiom",
        "discourse",
    ]

    feature_name: str

    evidence: str

    reason: str


class LinguisticAnalysisResult(BaseModel):
    """
    Final validated result returned by Agent 3.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    agent: str = (
        "linguistic_analysis_agent"
    )

    model_provider: str = "ollama"

    model_name: str

    transcript_source: str = (
        "validated_agent_2_transcript"
    )

    word_count: int = Field(
        ge=0,
    )

    summary: str = ""

    vocabulary_analysis: VocabularyAnalysis

    grammar_analysis: GrammarAnalysis

    regional_phrases: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    idioms: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    discourse_features: List[
        LinguisticFeature
    ] = Field(
        default_factory=list,
    )

    limitations: List[str] = Field(
        default_factory=list,
    )

    rejected_ungrounded_features: List[
        RejectedFeature
    ] = Field(
        default_factory=list,
    )

    classification_performed: bool = False
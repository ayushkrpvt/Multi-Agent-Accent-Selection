from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AccentHypothesis(BaseModel):
    accent: str

    display_name: str = ""

    rationale: str


class ValidationCheck(BaseModel):
    """One deterministic check computed in Python."""

    name: str

    result: Literal["pass", "warning", "fail", "not_available"]

    detail: str

    # Multiplier applied to the confidence (1.0 = no change).
    confidence_factor: float = 1.0


class ValidationLLMReview(BaseModel):
    """What the LLM critic returns (sent to Ollama as the format schema)."""

    model_config = ConfigDict(extra="forbid")

    reviewer_verdict: Literal["approve", "reject"] = Field(
        description="Your verdict on the predicted accent given the checks.",
    )

    reasoning: str = Field(
        min_length=1,
        description="3-5 sentences explaining the verdict, citing the checks.",
    )

    additional_concerns: List[str] = Field(
        default_factory=list,
        max_length=3,
        description="Concerns not already covered by the checks (may be empty).",
    )

    alternative_hypotheses: List[AccentHypothesis] = Field(
        default_factory=list,
        max_length=3,
        description="Plausible alternative accents, chosen ONLY from the candidate list.",
    )


class ValidationResult(BaseModel):
    agent: str

    predicted_accent: str

    predicted_accent_display: str = ""

    approved: bool

    confidence_adjustment: Literal["increase", "maintain", "decrease"]

    evidence_strength: Literal["strong", "moderate", "weak"]

    original_confidence: Optional[float] = None

    refined_confidence: Optional[float] = None

    checks: List[ValidationCheck] = Field(default_factory=list)

    supporting_evidence: List[str]

    conflicting_evidence: List[str]

    alternative_hypotheses: List[AccentHypothesis]

    reasoning: str

    reviewer_verdict: Optional[str] = None

    llm_review_status: str = "completed"

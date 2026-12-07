from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel


class AccentHypothesis(BaseModel):
    accent: str

    rationale: str


class ValidationResult(BaseModel):
    agent: str

    predicted_accent: str

    approved: bool

    confidence_adjustment: Literal[
        "increase",
        "maintain",
        "decrease",
    ]

    evidence_strength: Literal[
        "strong",
        "moderate",
        "weak",
    ]

    supporting_evidence: List[str]

    conflicting_evidence: List[str]

    alternative_hypotheses: List[
        AccentHypothesis
    ]

    reasoning: str
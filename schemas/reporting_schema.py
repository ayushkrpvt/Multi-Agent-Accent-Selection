from __future__ import annotations

from typing import List

from pydantic import BaseModel, ConfigDict, Field


class ReportNarrative(BaseModel):
    """Narrative text written by the LLM (sent to Ollama as the format schema)."""

    model_config = ConfigDict(extra="forbid")

    video_summary: str = Field(
        min_length=1,
        description="2-3 sentences: what the speaker talks about and the overall theme.",
    )

    linguistic_summary: str = Field(
        min_length=1,
        description="2-4 sentences on register, complexity, notable words/grammar and regional clues.",
    )

    classification_summary: str = Field(
        min_length=1,
        description="2-3 sentences on the predicted accent, its confidence and the runners-up.",
    )

    validation_summary: str = Field(
        min_length=1,
        description="2-3 sentences on whether the prediction was approved and why.",
    )

    conclusion: str = Field(
        min_length=1,
        description="2-3 sentence final assessment for a non-technical reader.",
    )

    key_findings: List[str] = Field(
        default_factory=list,
        max_length=5,
        description="3-5 short bullet findings, each with a number or quoted evidence.",
    )


class AccentReport(BaseModel):
    agent: str

    report: str

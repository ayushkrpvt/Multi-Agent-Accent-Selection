from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class AccentPrediction(BaseModel):
    accent: str

    score: float = Field(
        ge=-1.0,
        le=1.0,
    )


class AccentClassificationResult(BaseModel):
    agent: str

    model_provider: str

    model_name: str

    audio_path: str

    predicted_accent: str

    confidence: Optional[float] = None

    confidence_level: str

    second_prediction: str

    second_confidence: Optional[float] = None

    model_score: float = Field(
        ge=-1.0,
        le=1.0,
    )

    second_model_score: float = Field(
        ge=-1.0,
        le=1.0,
    )

    score_margin: float

    top_predictions: List[
        AccentPrediction
    ]

    transcript_used: bool

    linguistic_analysis_used: bool

    classification_performed: bool

    limitations: List[str]

    confidence_is_calibrated: bool = False
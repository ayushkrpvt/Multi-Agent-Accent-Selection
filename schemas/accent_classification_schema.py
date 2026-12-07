from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AccentPrediction(BaseModel):
    accent: str

    display_name: str = ""

    # Raw cosine similarity from the ECAPA model (-1..1).
    score: float = Field(ge=-1.0, le=1.0)

    # Model-derived probability from the audio only (softmax of cosines).
    probability: float = Field(default=0.0, ge=0.0, le=1.0)

    # Share of linguistic clues that point to this accent's variety.
    linguistic_support: float = Field(default=0.0, ge=0.0, le=1.0)

    # Final score: audio (80%) + linguistic support (20%), renormalised.
    combined_score: float = Field(default=0.0, ge=0.0, le=1.0)


class AccentClassificationResult(BaseModel):
    agent: str

    model_provider: str

    model_name: str

    audio_path: str

    predicted_accent: str

    predicted_accent_display: str = ""

    # Final confidence (combined score of the predicted accent).
    confidence: Optional[float] = None

    confidence_level: str

    # Accent ranked first by the audio model alone.
    audio_predicted_accent: str = ""

    audio_probability: Optional[float] = None

    second_prediction: str

    second_confidence: Optional[float] = None

    model_score: float = Field(ge=-1.0, le=1.0)

    second_model_score: float = Field(ge=-1.0, le=1.0)

    # Cosine-similarity margin between the top two accents (audio model).
    score_margin: float

    # Final-confidence margin between the top two accents.
    probability_margin: float = 0.0

    top_predictions: List[AccentPrediction]

    speech_seconds: Optional[float] = None

    audio_seconds: Optional[float] = None

    seconds_classified: Optional[float] = None

    speech_segments_used: bool = False

    segment_analysis: Dict[str, Any] = Field(default_factory=dict)

    # Raw cosine score for every accent label (audio model).
    all_audio_scores: Dict[str, float] = Field(default_factory=dict)

    linguistic_evidence_used: bool = False

    linguistic_changed_ranking: bool = False

    evidence_weights: Dict[str, float] = Field(default_factory=dict)

    transcript_used: bool

    linguistic_analysis_used: bool

    classification_performed: bool

    limitations: List[str]

    confidence_is_calibrated: bool = False

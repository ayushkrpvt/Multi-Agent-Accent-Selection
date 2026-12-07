from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from schemas.accent_classification_schema import (
    AccentClassificationResult,
)

from tools.accent_classification_tools import (
    predict_accent,
)

logger = logging.getLogger(__name__)

AGENT_NAME = "accent_classification_agent"


def accent_classification_agent(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Agent 4: Accent Classification Agent

    Inputs:
        Agent 1 -> audio_path
        Agent 2 -> transcript
        Agent 3 -> linguistic_analysis

    Primary evidence:
        audio_path

    Supporting context:
        transcript
        linguistic_analysis
    """

    try:
        # ==========================================================
        # Validate Agent 1
        # ==========================================================

        if (
            state.get("video_processing_status")
            != "success"
        ):
            raise ValueError(
                "Video Processing Agent did not complete successfully."
            )

        # ==========================================================
        # Validate Agent 2
        # ==========================================================

        if (
            state.get(
                "speech_to_text_status"
            )
            != "completed"
        ):
            raise ValueError(
                "Speech-to-Text Agent did not complete successfully."
            )

        # ==========================================================
        # Validate Agent 3
        # ==========================================================

        if (
            state.get(
                "linguistic_analysis_status"
            )
            != "completed"
        ):
            raise ValueError(
                "Linguistic Analysis Agent did not complete successfully."
            )

        # ==========================================================
        # Validate audio path
        # ==========================================================

        raw_audio_path = state.get(
            "audio_path"
        )

        if not raw_audio_path:
            raise ValueError(
                "audio_path not found."
            )

        audio_path = (
            Path(raw_audio_path)
            .expanduser()
            .resolve()
            .as_posix()
        )

        if not Path(audio_path).is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        logger.info(
            "Running Accent Classification on: %s",
            audio_path,
        )

        transcript = state.get(
            "transcript",
            "",
        )

        linguistic_analysis = state.get(
            "linguistic_analysis",
            {},
        )

        # ==========================================================
        # Run Model
        # ==========================================================

        prediction = predict_accent(
            audio_path=audio_path,
        )

        status = "completed"
        limitations = [
            "Cosine similarity scores are not calibrated probabilities; confidence is unavailable."
        ]

        # ==========================================================
        # Create Result
        # ==========================================================

        result = (
            AccentClassificationResult(
                agent=AGENT_NAME,

                model_provider="speechbrain",

                model_name="accent_ecapa",

                audio_path=audio_path,

                predicted_accent=prediction[
                    "predicted_accent"
                ],

                confidence=None,

                confidence_level="uncalibrated",

                second_prediction=
                    prediction[
                        "second_prediction"
                    ],

                second_confidence=None,

                model_score=prediction[
                    "model_score"
                ],

                second_model_score=prediction[
                    "second_model_score"
                ],

                score_margin=
                    prediction[
                        "score_margin"
                    ],

                top_predictions=
                    prediction[
                        "top_predictions"
                    ],

                transcript_used=bool(
                    transcript
                ),

                linguistic_analysis_used=bool(
                    linguistic_analysis
                ),

                classification_performed=True,

                limitations=limitations,

                confidence_is_calibrated=False,
            )
        )

        top_predictions = (
            prediction["top_predictions"]
        )

        alternative_accents = []

        for candidate in top_predictions[1:]:
            alternative_accents.append(
                {
                    "accent":
                        candidate["accent"],
                    "score":
                        candidate["score"],
                }
            )

        logger.info(
            "Accent Prediction: %s (cosine similarity %.4f)",
            result.predicted_accent,
            result.model_score,
        )

        return {
            "accent_classification":
                result.model_dump(),

            "accent_classification_status":
                status,

            "accent_classification_error":
                None,

            "predicted_accent":
                result.predicted_accent,

            "accent_confidence":
                result.confidence,

            "accent_confidence_level":
                result.confidence_level,

            "accent_confidence_is_calibrated":
                result.confidence_is_calibrated,

            "alternative_accents":
                alternative_accents,
        }

    except Exception as exc:

        logger.exception(
            "Accent Classification Agent failed."
        )

        error_message = str(exc)

        return {
            "accent_classification": {
                "agent": AGENT_NAME,
                "classification_performed": False,
                "limitations": [
                    error_message,
                ],
            },

            "accent_classification_status":
                "failed",

            "accent_classification_error":
                error_message,

            "predicted_accent":
                None,

            "accent_confidence":
                None,

            "accent_confidence_level":
                None,

            "accent_confidence_is_calibrated":
                False,

            "alternative_accents": [],
        }
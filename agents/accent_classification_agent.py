from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from config.settings import (
    ACCENT_OVERPREDICTED_LABELS,
    ACCENT_RELIABLE_LABELS,
    ACCENT_TO_VARIETY,
    AUDIO_EVIDENCE_WEIGHT,
    LINGUISTIC_EVIDENCE_WEIGHT,
    MINIMUM_ACCENT_SPEECH_SECONDS,
    RECOMMENDED_ACCENT_SPEECH_SECONDS,
    accent_display_name,
)
from schemas.accent_classification_schema import AccentClassificationResult
from tools.accent_classification_tools import (
    confidence_level,
    linguistic_support_distribution,
    predict_accent,
)

logger = logging.getLogger(__name__)

AGENT_NAME = "accent_classification_agent"


def combine_evidence(
    all_probabilities: Dict[str, float],
    linguistic_support: Dict[str, float],
) -> Dict[str, float]:
    """
    combined = AUDIO_EVIDENCE_WEIGHT * audio probability
             + LINGUISTIC_EVIDENCE_WEIGHT * linguistic support
    renormalised to sum to 1. Without linguistic clues: audio only.
    """

    if not linguistic_support:
        return dict(all_probabilities)

    combined = {
        label: AUDIO_EVIDENCE_WEIGHT * prob
        + LINGUISTIC_EVIDENCE_WEIGHT * linguistic_support.get(label, 0.0)
        for label, prob in all_probabilities.items()
    }
    total = sum(combined.values()) or 1.0
    return {label: value / total for label, value in combined.items()}


def _failed(message: str) -> Dict[str, Any]:
    return {
        "accent_classification": {
            "agent": AGENT_NAME,
            "classification_performed": False,
            "limitations": [message],
        },
        "accent_classification_status": "failed",
        "accent_classification_error": message,
        "predicted_accent": None,
        "accent_confidence": None,
        "accent_confidence_level": None,
        "accent_confidence_is_calibrated": False,
        "alternative_accents": [],
    }


def accent_classification_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agent 4: Accent Classification Agent

    Primary evidence (audio):
        SpeechBrain ECAPA (CommonAccent) on the speech parts of the audio,
        plus a segment-by-segment consistency check.

    Supporting evidence (transcript):
        Agent 3's variety signals (linguistic clues), weighted
        LINGUISTIC_EVIDENCE_WEIGHT (default 20%).

    Output: predicted accent, confidence score, confidence level,
    ranked alternatives.
    """

    try:
        if state.get("video_processing_status") != "success":
            raise ValueError("Video Processing Agent did not complete successfully.")

        if state.get("speech_to_text_status") != "completed":
            raise ValueError("Speech-to-Text Agent did not complete successfully.")

        raw_audio_path = state.get("audio_path")
        if not raw_audio_path:
            raise ValueError("audio_path not found.")

        audio_path = Path(raw_audio_path).expanduser().resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        linguistic = state.get("linguistic_analysis") or {}
        linguistic_ok = state.get("linguistic_analysis_status") == "completed"
        variety_signals = linguistic.get("variety_signals") if linguistic_ok else {}

        logger.info("Running accent classification on %s", audio_path)

        prediction = predict_accent(
            audio_path=str(audio_path),
            transcription_segments=state.get("transcription_segments"),
        )

        all_probs = prediction["all_probabilities"]
        support = linguistic_support_distribution(
            variety_signals, ACCENT_TO_VARIETY, list(all_probs)
        )
        combined = combine_evidence(all_probs, support)

        ranked = sorted(combined, key=lambda label: -combined[label])
        cosine_by_label = prediction["all_scores"]
        top_labels = ranked[:5]

        top_predictions = [
            {
                "accent": label,
                "display_name": accent_display_name(label),
                "score": cosine_by_label[label],
                "probability": round(all_probs[label], 4),
                "linguistic_support": round(support.get(label, 0.0), 4),
                "combined_score": round(combined[label], 4),
            }
            for label in top_labels
        ]

        predicted = ranked[0]
        second = ranked[1]
        confidence = combined[predicted]
        margin = combined[predicted] - combined[second]

        limitations: List[str] = [
            "Confidence values are derived from the model's similarity scores; "
            "they are not calibrated probabilities.",
        ]
        speech_seconds = prediction["speech_seconds"]
        if speech_seconds < MINIMUM_ACCENT_SPEECH_SECONDS:
            limitations.append(
                f"Only {speech_seconds:.0f}s of speech was available "
                f"(minimum {MINIMUM_ACCENT_SPEECH_SECONDS:.0f}s)."
            )
        elif speech_seconds < RECOMMENDED_ACCENT_SPEECH_SECONDS:
            limitations.append(
                f"{speech_seconds:.0f}s of speech is below the recommended "
                f"{RECOMMENDED_ACCENT_SPEECH_SECONDS:.0f}s."
            )
        if not prediction["speech_segments_used"]:
            limitations.append(
                "Speech segments were not available, so the whole audio "
                "(including any silence or music) was classified."
            )
        if not support:
            limitations.append(
                "No usable linguistic clues; the prediction is based on audio only."
            )

        if predicted in ACCENT_OVERPREDICTED_LABELS:
            alternatives = ", ".join(accent_display_name(l) for l in ranked[1:3])
            limitations.append(
                f"In testing, this model often labelled other accents (e.g. Canadian, Welsh, "
                f"Irish, Bermudian) as {accent_display_name(predicted)}; consider the "
                f"alternatives ({alternatives})."
            )
        elif predicted not in ACCENT_RELIABLE_LABELS:
            limitations.append(
                f"{accent_display_name(predicted)} is an accent the model recognised less "
                "reliably in testing; treat the prediction with caution."
            )

        changed = predicted != prediction["predicted_accent"]
        if changed:
            limitations.append(
                f"Linguistic clues changed the ranking: the audio model alone ranked "
                f"{accent_display_name(prediction['predicted_accent'])} first."
            )

        result = AccentClassificationResult(
            agent=AGENT_NAME,
            model_provider="speechbrain",
            model_name="accent_ecapa (CommonAccent)",
            audio_path=audio_path.as_posix(),
            predicted_accent=predicted,
            predicted_accent_display=accent_display_name(predicted),
            confidence=round(confidence, 4),
            confidence_level=confidence_level(confidence, margin),
            audio_predicted_accent=prediction["predicted_accent"],
            audio_probability=prediction["probability"],
            second_prediction=second,
            second_confidence=round(combined[second], 4),
            model_score=cosine_by_label[predicted],
            second_model_score=cosine_by_label[second],
            score_margin=round(cosine_by_label[predicted] - cosine_by_label[second], 4),
            probability_margin=round(margin, 4),
            top_predictions=top_predictions,
            speech_seconds=speech_seconds,
            audio_seconds=prediction["audio_seconds"],
            seconds_classified=prediction["seconds_classified"],
            speech_segments_used=prediction["speech_segments_used"],
            segment_analysis=prediction["segment_analysis"],
            all_audio_scores=prediction["all_scores"],
            linguistic_evidence_used=bool(support),
            linguistic_changed_ranking=changed,
            evidence_weights=(
                {"audio": AUDIO_EVIDENCE_WEIGHT, "linguistic": LINGUISTIC_EVIDENCE_WEIGHT}
                if support
                else {"audio": 1.0, "linguistic": 0.0}
            ),
            transcript_used=bool(state.get("transcript")),
            linguistic_analysis_used=bool(support),
            classification_performed=True,
            limitations=limitations,
            confidence_is_calibrated=False,
        )

        logger.info(
            "Accent prediction: %s (confidence %.2f, level %s)",
            result.predicted_accent,
            confidence,
            result.confidence_level,
        )

        return {
            "accent_classification": result.model_dump(),
            "accent_classification_status": "completed",
            "accent_classification_error": None,
            "predicted_accent": result.predicted_accent,
            "accent_confidence": result.confidence,
            "accent_confidence_level": result.confidence_level,
            "accent_confidence_is_calibrated": False,
            "alternative_accents": [
                {
                    "accent": p["accent"],
                    "display_name": p["display_name"],
                    "score": p["score"],
                    "probability": p["probability"],
                    "combined_score": p["combined_score"],
                }
                for p in top_predictions[1:]
            ],
        }

    except Exception as exc:
        logger.exception("Accent Classification Agent failed.")
        return _failed(str(exc))

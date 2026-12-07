from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from speechbrain.inference.classifiers import (
    EncoderClassifier,
)
from speechbrain.utils.fetching import (
    LocalStrategy,
)

MODEL_PATH = (
    Path("models/accent_ecapa")
    .resolve()
)

_classifier = None


def get_accent_classifier():
    """
    Load the SpeechBrain accent classifier once.
    """

    global _classifier

    if _classifier is not None:
        return _classifier

    _classifier = (
        EncoderClassifier.from_hparams(
            source=str(MODEL_PATH),
            savedir="tmp_accent_model",
            local_strategy=LocalStrategy.COPY,
        )
    )
    _classifier.hparams.label_encoder.expect_len(
        _classifier.hparams.n_languages
    )

    return _classifier


def predict_accent(
    audio_path: str,
) -> Dict[str, Any]:
    """
    Predict accent using the ECAPA model.
    """

    normalized_audio_path = (
        Path(audio_path)
        .expanduser()
        .resolve()
        .as_posix()
    )

    if not Path(normalized_audio_path).is_file():
        raise FileNotFoundError(
            f"Audio file not found: {normalized_audio_path}"
        )

    classifier = (
        get_accent_classifier()
    )

    (
        out_prob,
        score,
        index,
        label,
    ) = classifier.classify_file(
        normalized_audio_path
    )

    scores = out_prob.reshape(-1).tolist()

    labels = (
        classifier.hparams
        .label_encoder
        .ind2lab
    )

    predictions = []

    for idx, score in enumerate(scores):
        predictions.append(
            {
                "accent": labels[idx],
                "score": float(score),
            }
        )

    predictions.sort(
        key=lambda x: x[
            "score"
        ],
        reverse=True,
    )

    top_prediction = predictions[0]

    second_prediction = (
        predictions[1]
        if len(predictions) > 1
        else {
            "accent": "unknown",
            "score": 0.0,
        }
    )

    score_margin = (
        top_prediction["score"]
        - second_prediction["score"]
    )

    return {
        "predicted_accent":
            top_prediction["accent"],

        "model_score":
            top_prediction["score"],

        "second_prediction":
            second_prediction["accent"],

        "second_model_score":
            second_prediction["score"],

        "score_margin":
            score_margin,

        "top_predictions":
            predictions[:5],
    }
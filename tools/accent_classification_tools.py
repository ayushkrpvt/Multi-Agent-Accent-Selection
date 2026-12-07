"""
Agent 4 tools: SpeechBrain ECAPA accent classifier (CommonAccent, local).

What is new compared with the first version:
  * Model path is resolved from the project root (works from any folder).
  * Only the SPEECH parts of the audio are classified (using Agent 2's
    transcription segments), so silence and music do not affect the result.
  * Confidence scores: cosine similarities are converted into
    model-derived probabilities (softmax with ACCENT_SOFTMAX_SCALE).
  * Segment-level analysis: the speech is cut into ~8 s windows and each
    window is classified, giving a consistency (agreement) measure.
  * Audio is read with soundfile and classified with classify_batch, so
    torchaudio's file backends are not needed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config.settings import (
    ACCENT_MAX_SEGMENTS,
    ACCENT_MODEL_BIAS,
    ACCENT_MODEL_DEVICE,
    ACCENT_MODEL_PATH,
    ACCENT_MODEL_SAVEDIR,
    ACCENT_PRIOR_CORRECTION,
    ACCENT_SEGMENT_SECONDS,
    ACCENT_SOFTMAX_SCALE,
    NORMALIZED_SAMPLE_RATE,
)

logger = logging.getLogger(__name__)

MAX_CLASSIFY_SECONDS = 180.0
SEGMENT_PADDING_SECONDS = 0.15

_classifier = None


def get_accent_classifier():
    """Load the local SpeechBrain accent classifier once."""

    global _classifier

    if _classifier is not None:
        return _classifier

    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    model_path = Path(ACCENT_MODEL_PATH).expanduser().resolve()

    required = ["hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "accent_encoder.txt"]
    missing = [name for name in required if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Accent model files missing in {model_path}: {', '.join(missing)}"
        )

    _classifier = EncoderClassifier.from_hparams(
        source=str(model_path),
        savedir=str(ACCENT_MODEL_SAVEDIR),
        local_strategy=LocalStrategy.COPY,
        # Force every checkpoint to load from the local folder, even if
        # hyperparams.yaml still points to the Hugging Face repository.
        overrides={"pretrained_path": str(model_path)},
        run_opts={"device": ACCENT_MODEL_DEVICE},
    )
    _classifier.hparams.label_encoder.expect_len(_classifier.hparams.n_languages)

    return _classifier


# =============================================================================
# Audio helpers
# =============================================================================

def load_audio(audio_path: str) -> np.ndarray:
    """Read a mono float32 waveform at 16 kHz (Agent 1 already normalised it)."""

    import soundfile as sf

    waveform, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sample_rate != NORMALIZED_SAMPLE_RATE:
        import librosa

        waveform = librosa.resample(
            waveform, orig_sr=sample_rate, target_sr=NORMALIZED_SAMPLE_RATE
        )

    return waveform.astype(np.float32)


def speech_regions_from_segments(
    segments: Optional[Sequence[Dict[str, Any]]],
    total_seconds: float,
) -> List[Tuple[float, float]]:
    """Return merged (start, end) speech regions from Agent 2 segments."""

    regions: List[Tuple[float, float]] = []

    for segment in segments or []:
        try:
            start = max(0.0, float(segment["start"]) - SEGMENT_PADDING_SECONDS)
            end = min(total_seconds, float(segment["end"]) + SEGMENT_PADDING_SECONDS)
        except (KeyError, TypeError, ValueError):
            continue
        if end - start < 0.3:
            continue
        if regions and start <= regions[-1][1]:
            regions[-1] = (regions[-1][0], max(regions[-1][1], end))
        else:
            regions.append((start, end))

    return regions


def extract_speech(
    waveform: np.ndarray,
    segments: Optional[Sequence[Dict[str, Any]]],
) -> Tuple[np.ndarray, float, bool]:
    """
    Concatenate speech regions. Returns (speech waveform, speech seconds,
    whether segments were used).
    """

    sr = NORMALIZED_SAMPLE_RATE
    total_seconds = len(waveform) / sr
    regions = speech_regions_from_segments(segments, total_seconds)

    if not regions:
        return waveform, total_seconds, False

    pieces = [waveform[int(s * sr):int(e * sr)] for s, e in regions]
    speech = np.concatenate([p for p in pieces if len(p)]) if pieces else waveform

    if len(speech) < sr:  # less than one second: fall back to full audio
        return waveform, total_seconds, False

    return speech, len(speech) / sr, True


def split_windows(speech: np.ndarray) -> List[np.ndarray]:
    """Evenly spaced windows of ACCENT_SEGMENT_SECONDS (at most ACCENT_MAX_SEGMENTS)."""

    sr = NORMALIZED_SAMPLE_RATE
    size = int(ACCENT_SEGMENT_SECONDS * sr)

    if len(speech) < size * 1.5:
        return []

    count = min(ACCENT_MAX_SEGMENTS, len(speech) // size)
    if count < 2:
        return []

    starts = np.linspace(0, len(speech) - size, count).astype(int)
    return [speech[s:s + size] for s in starts]


# =============================================================================
# Scoring
# =============================================================================

def cosine_to_probabilities(cosines: np.ndarray, scale: float = ACCENT_SOFTMAX_SCALE) -> np.ndarray:
    logits = scale * cosines
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def apply_prior_correction(cosines: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Subtract the per-accent bias (only when ACCENT_PRIOR_CORRECTION > 0)."""

    if ACCENT_PRIOR_CORRECTION <= 0:
        return cosines
    bias = np.array([ACCENT_MODEL_BIAS.get(label, 0.0) for label in labels], dtype=np.float32)
    return cosines - ACCENT_PRIOR_CORRECTION * bias


def _classify(classifier, waveforms: List[np.ndarray]) -> np.ndarray:
    """Return cosine scores, shape (batch, n_accents)."""

    import torch

    lengths = [len(w) for w in waveforms]
    longest = max(lengths)
    batch = np.zeros((len(waveforms), longest), dtype=np.float32)
    for i, w in enumerate(waveforms):
        batch[i, :len(w)] = w

    wavs = torch.from_numpy(batch)
    rel_lens = torch.tensor([length / longest for length in lengths], dtype=torch.float32)

    with torch.no_grad():
        out_prob, _, _, _ = classifier.classify_batch(wavs, rel_lens)

    return out_prob.reshape(len(waveforms), -1).cpu().numpy()


def confidence_level(probability: float, margin: float) -> str:
    if probability >= 0.70 and margin >= 0.30:
        return "high"
    if probability >= 0.50 and margin >= 0.15:
        return "medium"
    return "low"


def predict_accent(
    audio_path: str,
    transcription_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Classify the accent of the speech in `audio_path`.

    Returns a dict with the overall prediction, probabilities for the top
    accents, and a segment-level consistency analysis.
    """

    normalized_audio_path = Path(audio_path).expanduser().resolve()

    if not normalized_audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {normalized_audio_path}")

    classifier = get_accent_classifier()
    labels = [classifier.hparams.label_encoder.ind2lab[i] for i in range(classifier.hparams.n_languages)]

    waveform = load_audio(str(normalized_audio_path))
    speech, speech_seconds, used_segments = extract_speech(waveform, transcription_segments)

    max_samples = int(MAX_CLASSIFY_SECONDS * NORMALIZED_SAMPLE_RATE)
    overall_audio = speech[:max_samples]

    cosines = _classify(classifier, [overall_audio])[0]
    probabilities = cosine_to_probabilities(apply_prior_correction(cosines, labels))

    order = np.argsort(-probabilities)
    predictions = [
        {
            "accent": labels[i],
            "score": round(float(cosines[i]), 4),
            "probability": round(float(probabilities[i]), 4),
        }
        for i in order
    ]

    top, second = predictions[0], predictions[1]

    # ---------------- segment-level consistency ----------------
    windows = split_windows(speech)
    segment_analysis: Dict[str, Any] = {
        "performed": False,
        "segment_seconds": ACCENT_SEGMENT_SECONDS,
        "segments_analysed": 0,
        "agreement": None,
        "votes": {},
        "segments": [],
    }

    if windows:
        window_cosines = _classify(classifier, windows)
        window_probs = cosine_to_probabilities(apply_prior_correction(window_cosines, labels))
        votes: Dict[str, int] = {}
        segment_rows = []
        for index, row in enumerate(window_probs):
            best = int(np.argmax(row))
            votes[labels[best]] = votes.get(labels[best], 0) + 1
            segment_rows.append(
                {
                    "segment": index + 1,
                    "top_accent": labels[best],
                    "probability": round(float(row[best]), 4),
                }
            )
        agreement = votes.get(top["accent"], 0) / len(windows)
        segment_analysis.update(
            {
                "performed": True,
                "segments_analysed": len(windows),
                "agreement": round(agreement, 3),
                "votes": dict(sorted(votes.items(), key=lambda kv: -kv[1])),
                "segments": segment_rows,
            }
        )

    return {
        "predicted_accent": top["accent"],
        "model_score": top["score"],
        "probability": top["probability"],
        "second_prediction": second["accent"],
        "second_model_score": second["score"],
        "second_probability": second["probability"],
        "score_margin": round(top["score"] - second["score"], 4),
        "probability_margin": round(top["probability"] - second["probability"], 4),
        "top_predictions": predictions[:5],
        "all_probabilities": {p["accent"]: p["probability"] for p in predictions},
        "all_scores": {p["accent"]: p["score"] for p in predictions},
        "speech_seconds": round(speech_seconds, 2),
        "audio_seconds": round(len(waveform) / NORMALIZED_SAMPLE_RATE, 2),
        "speech_segments_used": used_segments,
        "seconds_classified": round(len(overall_audio) / NORMALIZED_SAMPLE_RATE, 2),
        "segment_analysis": segment_analysis,
        "softmax_scale": ACCENT_SOFTMAX_SCALE,
        "prior_correction": ACCENT_PRIOR_CORRECTION,
    }


def linguistic_support_distribution(
    variety_signals: Optional[Dict[str, float]],
    accent_to_variety: Dict[str, str],
    labels: Sequence[str],
) -> Dict[str, float]:
    """
    Share of Agent 3's clue score that points to each accent's variety.

    A "British English" clue supports england, scotland and wales equally
    (each gets the full British share). Returns {} when there are no clues.
    """

    if not variety_signals:
        return {}

    positive = {k: max(0.0, float(v)) for k, v in variety_signals.items()}
    total = sum(positive.values())
    if total <= 0:
        return {}

    support = {
        label: round(positive.get(accent_to_variety.get(label, ""), 0.0) / total, 4)
        for label in labels
    }

    return support if any(support.values()) else {}

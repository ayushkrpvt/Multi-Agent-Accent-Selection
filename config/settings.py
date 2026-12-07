from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set
from dotenv import load_dotenv

# =============================================================================
# Project paths
# =============================================================================

# Expected location:
# Multi-Agent-Accent-Selection/config/settings.py
#
# Path(__file__).resolve().parent       -> config/
# Path(__file__).resolve().parent.parent -> project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
    override=False,
)

GOOGLE_GENAI_USE_HTTPX = os.getenv(
    "GOOGLE_GENAI_USE_HTTPX",
    "true",
).lower() in {
    "1",
    "true",
    "yes",
}
DATA_DIR = PROJECT_ROOT / "data"

DOWNLOADS_DIR = DATA_DIR / "downloads"
AUDIO_DIR = DATA_DIR / "audio"
OUTPUTS_DIR = DATA_DIR / "outputs"

MODELS_DIR = PROJECT_ROOT / "models"

WHISPER_MODEL_DIR = (
    MODELS_DIR
    / "whisper"
    / "faster-whisper-small"
)

# Configure this when the Agent 4 accent-classification model is added.
ACCENT_MODEL_DIR = (
    MODELS_DIR
    / "accent_classifier"
)


# =============================================================================
# Runtime directory creation
# =============================================================================

RUNTIME_DIRECTORIES: List[Path] = [
    DATA_DIR,
    DOWNLOADS_DIR,
    AUDIO_DIR,
    OUTPUTS_DIR,
]
# =============================================================================
# Gemini configuration
# =============================================================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY"
)

GEMINI_MODEL_NAME = os.getenv(
    "GEMINI_MODEL_NAME",
    "gemini-2.5-flash",
)

def create_project_directories() -> None:
    """
    Create runtime directories if they do not already exist.

    Model directories are not created automatically because they must
    contain actual downloaded model files.
    """

    for directory in RUNTIME_DIRECTORIES:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# =============================================================================
# Shared agent names
# =============================================================================

VIDEO_PROCESSING_AGENT_NAME = "video_processing_agent"
SPEECH_TO_TEXT_AGENT_NAME = "speech_to_text_agent"
LINGUISTIC_ANALYSIS_AGENT_NAME = "linguistic_analysis_agent"
ACCENT_CLASSIFICATION_AGENT_NAME = "accent_classification_agent"


# =============================================================================
# Shared workflow statuses
# =============================================================================

STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_NO_SPEECH = "no_speech"
STATUS_UNCERTAIN = "uncertain"


# =============================================================================
# Shared workflow state keys
# =============================================================================

STATE_KEY_RUN_ID = "run_id"
STATE_KEY_VIDEO_URL = "video_url"
STATE_KEY_AUDIO_PATH = "audio_path"
STATE_KEY_TRANSCRIPT = "transcript"
STATE_KEY_TRACE = "trace"

STATE_KEY_VIDEO_PROCESSING = "video_processing"

STATE_KEY_SPEECH_TO_TEXT_STATUS = (
    "speech_to_text_status"
)

STATE_KEY_LINGUISTIC_ANALYSIS = (
    "linguistic_analysis"
)

STATE_KEY_LINGUISTIC_ANALYSIS_STATUS = (
    "linguistic_analysis_status"
)

STATE_KEY_ACCENT_CLASSIFICATION = (
    "accent_classification"
)

STATE_KEY_ACCENT_CLASSIFICATION_STATUS = (
    "accent_classification_status"
)


# =============================================================================
# Agent 1: Video Processing Agent
# =============================================================================

VIDEO_URL_STATE_KEY = "video_url"

SUPPORTED_URL_SCHEMES: Set[str] = {
    "http",
    "https",
}

SUPPORTED_VIDEO_DOMAINS: Set[str] = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
}

SUPPORTED_MEDIA_EXTENSIONS: Set[str] = {
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
    ".avi",
    ".m4a",
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".aac",
}

# Maximum accepted media duration: 30 minutes.
MAXIMUM_MEDIA_DURATION_SECONDS = 30 * 60

# Maximum accepted media size: 500 MB.
MAXIMUM_DOWNLOAD_SIZE_BYTES = 500 * 1024 * 1024

# Base filename used for downloaded media.
# The Agent 1 implementation may append the actual extension.
DOWNLOADED_MEDIA_BASENAME = "source"

# Standard audio output created by Agent 1.
NORMALIZED_AUDIO_FILENAME = "normalized_audio.wav"

# Faster-Whisper works well with 16 kHz mono speech audio.
NORMALIZED_SAMPLE_RATE = 16_000
NORMALIZED_CHANNELS = 1

# Two bytes means 16-bit PCM audio.
NORMALIZED_SAMPLE_WIDTH_BYTES = 2


# =============================================================================
# Agent 2: Speech-to-Text Agent
# =============================================================================

WHISPER_DEVICE = os.getenv(
    "WHISPER_DEVICE",
    "cpu",
)

WHISPER_COMPUTE_TYPE = os.getenv(
    "WHISPER_COMPUTE_TYPE",
    "int8",
)

# English is forced because the project analyzes English accents.
#
# To enable automatic language detection, set:
#
#     WHISPER_LANGUAGE = None
#
WHISPER_LANGUAGE: Optional[str] = "en"

WHISPER_BEAM_SIZE = 5

WHISPER_CONDITION_ON_PREVIOUS_TEXT = False
WHISPER_WORD_TIMESTAMPS = True
WHISPER_LOCAL_FILES_ONLY = True

SUPPORTED_AUDIO_EXTENSIONS: Set[str] = {
    ".wav",
    ".mp3",
    ".m4a",
    ".mp4",
    ".webm",
    ".ogg",
    ".flac",
    ".aac",
}

# Clips shorter than this value are transcribed without VAD because VAD
# can mistakenly remove very short speech.
SHORT_AUDIO_THRESHOLD_SECONDS = 5.0

VAD_MIN_SILENCE_DURATION_MS = 300
VAD_SPEECH_PAD_MS = 400

# Agent 2 transcript validation.
MINIMUM_AVERAGE_WORD_PROBABILITY = 0.35
MINIMUM_TRANSCRIPT_WORDS = 2

# Common non-speech outputs and possible Whisper hallucinations.
REJECTED_TRANSCRIPTS: Set[str] = {
    "beep",
    "beeping",
    "music",
    "noise",
    "silence",
    "sound",
    "audio",
    "applause",
    "background noise",
    "no speech",
    "inaudible",
}


# =============================================================================
# Shared Ollama configuration (Agents 3, 5, and 6)
# =============================================================================

# The value must match the exact model name displayed by:
#
#     ollama list
#
# You can override it temporarily in Windows Command Prompt:
#
#     set OLLAMA_MODEL_NAME=llama3.2:3b
#
OLLAMA_MODEL_NAME = os.getenv(
    "OLLAMA_MODEL_NAME",
    "llama3.2:latest",
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

# Deterministic outputs for agents.
OLLAMA_TEMPERATURE = 0.0

# Context window in tokens. The Agent 3 prompt plus a transcript needs
# roughly 2,000-5,000 tokens. With the old value of 2048, Ollama silently
# dropped the start of the prompt (the instructions), which is why Agent 3
# sometimes ignored its rules or returned broken JSON.
# 8192 uses about 1 GB extra RAM with llama3.2 (3B). Lower to 4096 only if
# the laptop runs out of memory.
OLLAMA_NUM_CTX = int(
    os.getenv(
        "OLLAMA_NUM_CTX",
        "8192",
    )
)

# Maximum tokens Ollama may generate per reply. Stops small models that
# get stuck repeating the same words (it happened with llama3.2 on some
# transcripts and caused 3-minute timeouts).
OLLAMA_NUM_PREDICT = int(
    os.getenv(
        "OLLAMA_NUM_PREDICT",
        "1800",
    )
)

# Penalises repeated tokens (1.0 = off).
OLLAMA_REPEAT_PENALTY = float(
    os.getenv(
        "OLLAMA_REPEAT_PENALTY",
        "1.15",
    )
)

# Longest text value allowed in any JSON field (characters).
OLLAMA_MAX_FIELD_CHARS = 400

# How many times an agent re-asks Ollama when the reply does not match
# its schema. Each retry tells the model what was wrong.
OLLAMA_MAX_RETRIES = int(
    os.getenv(
        "OLLAMA_MAX_RETRIES",
        "2",
    )
)

# Increased timeout for long reports.
OLLAMA_REQUEST_TIMEOUT_SECONDS = int(
    os.getenv(
        "OLLAMA_REQUEST_TIMEOUT_SECONDS",
        "180",
    )
)

# Agent 3 requires more text than Agent 2's basic speech validation.
MINIMUM_LINGUISTIC_ANALYSIS_WORDS = 15

# Long transcripts are cut to this many words before being sent to the
# LLM (the deterministic lexicon scan still uses the full transcript).
MAXIMUM_LINGUISTIC_LLM_WORDS = int(
    os.getenv(
        "MAXIMUM_LINGUISTIC_LLM_WORDS",
        "900",
    )
)

# Single words in REGIONAL_LEXICON that also have an everyday meaning in
# every variety ("line", "mate", "grand" ...). A match on one of these is
# only a weak clue.
AMBIGUOUS_LEXICON_TERMS: Set[str] = {
    "flat", "lift", "boot", "bonnet", "holiday", "line", "trunk", "hood",
    "trash", "cookie", "football", "highway", "mate", "grand", "press",
    "robot", "dairy", "just now", "underground", "chemist", "subway",
    "truck", "vacation", "apartment", "elevator", "queue", "biscuit",
    "rubbish", "order for", "togs", "now now", "thongs", "footpath",
}

SUPPORTED_LINGUISTIC_VARIETIES: List[str] = [
    "American English",
    "British English",
    "Indian English",
    "Australian English",
    "Canadian English",
    "Irish English",
    "New Zealand English",
    "South African English",
    "Other or unclear",
]


# =============================================================================
# Agent 3: Regional linguistic lexicon
#
# These expressions are deterministic linguistic clues.
# A matching expression does not prove a speaker's accent.
# =============================================================================

REGIONAL_LEXICON: Dict[str, Set[str]] = {
    "British English": {
        "flat",
        "lift",
        "lorry",
        "boot",
        "bonnet",
        "holiday",
        "queue",
        "petrol",
        "postcode",
        "rubbish",
        "biscuit",
        "trainers",
        "mobile phone",
        "car park",
        "chemist",
        "underground",
        "motorway",
        "football",
        "at the weekend",
    },
    "American English": {
        "apartment",
        "elevator",
        "truck",
        "trunk",
        "hood",
        "vacation",
        "line",
        "gasoline",
        "zip code",
        "trash",
        "cookie",
        "sneakers",
        "cell phone",
        "parking lot",
        "drugstore",
        "subway",
        "highway",
        "soccer",
        "on the weekend",
    },
    "Indian English": {
        "prepone",
        "do the needful",
        "out of station",
        "revert back",
        "cousin brother",
        "cousin sister",
        "pass out of college",
        "kindly revert",
        "good name",
        "timepass",
        "batchmate",
        "crore",
        "lakh",
        "within today",
        "discuss about",
        "order for",
    },
    "Australian English": {
        "arvo",
        "brekkie",
        "servo",
        "bottle-o",
        "footpath",
        "ute",
        "esky",
        "thongs",
        "mate",
        "no worries",
        "good on you",
    },
    "Canadian English": {
        "toque",
        "washroom",
        "loonie",
        "toonie",
        "double-double",
        "hydro bill",
    },
    "Irish English": {
        "grand",
        "craic",
        "your man",
        "your one",
        "giving out",
        "press",
        "after doing",
    },
    "New Zealand English": {
        "jandals",
        "chilly bin",
        "dairy",
        "togs",
        "sweet as",
    },
    "South African English": {
        "robot",
        "braai",
        "bakkie",
        "lekker",
        "now now",
        "just now",
    },
}


# =============================================================================
# Agent 4: Accent Classification Agent
#
# These settings prepare the project for Agent 4. The actual class labels
# must come from the selected trained accent-classification model.
# =============================================================================

ACCENT_MODEL_DEVICE = os.getenv(
    "ACCENT_MODEL_DEVICE",
    "cpu",
)

# Local SpeechBrain model folder (must contain hyperparams.yaml,
# embedding_model.ckpt, classifier.ckpt and accent_encoder.txt).
ACCENT_MODEL_PATH = Path(
    os.getenv(
        "ACCENT_MODEL_PATH",
        str(MODELS_DIR / "accent_ecapa"),
    )
)

# Folder where SpeechBrain copies the model files when loading.
ACCENT_MODEL_SAVEDIR = PROJECT_ROOT / "tmp_accent_model"

# The CommonAccent ECAPA model outputs cosine similarities (-1..1), not
# probabilities. Agent 4 converts them with softmax(scale * cosine).
# The model was trained with scale 30, but that saturates (a 0.58 vs 0.32
# cosine gives 100%), so a softer scale of 10 is used for readable
# confidence values. These are model-derived, NOT calibrated probabilities.
ACCENT_SOFTMAX_SCALE = float(
    os.getenv(
        "ACCENT_SOFTMAX_SCALE",
        "10",
    )
)

# Optional prior (bias) correction. The model was trained on imbalanced
# Common Voice data and over-predicts US and England. When > 0, Agent 4
# subtracts strength * ACCENT_MODEL_BIAS from the cosine scores.
# Measured on 33 YouTube clips (evaluation/): strength 0.5-1.0 improved
# top-1 from 9/33 to 11/33 and top-3 from 18/33 to 22/33 - a small gain,
# so it is OFF by default. Try 0.5 to experiment.
ACCENT_PRIOR_CORRECTION = float(
    os.getenv(
        "ACCENT_PRIOR_CORRECTION",
        "0.0",
    )
)

# Mean cosine score per accent on a balanced set of 33 clips
# (python -m evaluation.prior_correction_cv).
ACCENT_MODEL_BIAS: Dict[str, float] = {
    "african": 0.1372, "australia": 0.3065, "bermuda": 0.1140, "canada": 0.2304,
    "england": 0.4719, "hongkong": 0.2265, "indian": 0.2490, "ireland": 0.1659,
    "malaysia": 0.1224, "newzealand": 0.1411, "philippines": 0.1726,
    "scotland": 0.2331, "singapore": 0.2207, "southatlandtic": 0.1715,
    "us": 0.4070, "wales": 0.2593,
}

# Accents the model recognised reliably in our evaluation. Other accents
# were mostly labelled as England or US.
ACCENT_RELIABLE_LABELS: Set[str] = {"us", "england", "indian", "australia", "scotland"}

# Labels the model over-predicts for other accents.
ACCENT_OVERPREDICTED_LABELS: Set[str] = {"us", "england"}

# Segment-level analysis: the speech is cut into windows of this length
# and each window is classified separately to measure consistency.
ACCENT_SEGMENT_SECONDS = 8.0
ACCENT_MAX_SEGMENTS = 12

# Readable names for the 16 CommonAccent labels.
ACCENT_DISPLAY_NAMES: Dict[str, str] = {
    "us": "American (US)",
    "england": "English (England)",
    "scotland": "Scottish",
    "wales": "Welsh",
    "ireland": "Irish",
    "canada": "Canadian",
    "australia": "Australian",
    "newzealand": "New Zealand",
    "indian": "Indian",
    "african": "Southern African",
    "malaysia": "Malaysian",
    "singapore": "Singaporean",
    "philippines": "Filipino",
    "hongkong": "Hong Kong",
    "bermuda": "Bermudian",
    "southatlandtic": "South Atlantic",
}

# Which English variety (used by Agent 3) each accent label belongs to.
# Used to check whether linguistic clues agree with the acoustic model.
ACCENT_TO_VARIETY: Dict[str, str] = {
    "us": "American English",
    "england": "British English",
    "scotland": "British English",
    "wales": "British English",
    "ireland": "Irish English",
    "canada": "Canadian English",
    "australia": "Australian English",
    "newzealand": "New Zealand English",
    "indian": "Indian English",
    "african": "South African English",
}


def accent_display_name(label: Optional[str]) -> str:
    """Return a readable accent name for a model label."""

    if not label:
        return "N/A"

    key = str(label).strip().lower()

    return ACCENT_DISPLAY_NAMES.get(
        key,
        str(label).replace("_", " ").title(),
    )


# Minimum actual speech duration required for classification.
MINIMUM_ACCENT_SPEECH_SECONDS = 10.0

# Preferred duration for a more reliable accent prediction.
RECOMMENDED_ACCENT_SPEECH_SECONDS = 30.0

# Prediction is accepted only when the highest classifier score reaches
# this threshold.
MINIMUM_ACCENT_CONFIDENCE = 0.60

# Difference required between the highest and second-highest
# probabilities.
MINIMUM_ACCENT_SCORE_MARGIN = 0.15

# Share of speech segments that must agree with the overall prediction.
MINIMUM_SEGMENT_AGREEMENT = 0.60

# The initial Agent 4 implementation should process a single speaker.
REQUIRE_SINGLE_SPEAKER = True

# Audio should remain the main source of accent evidence.
AUDIO_EVIDENCE_WEIGHT = 0.80

# Agent 3 linguistic evidence is supporting evidence only.
LINGUISTIC_EVIDENCE_WEIGHT = 0.20


# =============================================================================
# Logging configuration
# =============================================================================

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
).upper()

LOG_FORMAT = (
    "%(asctime)s | "
    "%(levelname)s | "
    "%(name)s | "
    "%(message)s"
)


def configure_logging() -> None:
    """
    Configure application-wide logging.

    Call this once from the main application entry point.
    """

    numeric_level = getattr(
        logging,
        LOG_LEVEL,
        logging.INFO,
    )

    logging.basicConfig(
        level=numeric_level,
        format=LOG_FORMAT,
    )


# =============================================================================
# Configuration validation
# =============================================================================

def validate_common_settings(
    check_model_files: bool = False,
) -> None:
    """
    Validate common configuration values.

    Args:
        check_model_files:
            When True, also verify that the local Faster-Whisper model
            directory and its required files exist.

            Keep this False during general imports so Agent 1 and Agent 3
            can still be imported independently.
    """

    errors: List[str] = []

    if NORMALIZED_SAMPLE_RATE <= 0:
        errors.append(
            "NORMALIZED_SAMPLE_RATE must be greater than zero."
        )

    if NORMALIZED_CHANNELS not in {1, 2}:
        errors.append(
            "NORMALIZED_CHANNELS must be either 1 or 2."
        )

    if NORMALIZED_SAMPLE_WIDTH_BYTES not in {1, 2, 3, 4}:
        errors.append(
            "NORMALIZED_SAMPLE_WIDTH_BYTES must be one of "
            "1, 2, 3, or 4."
        )

    if MAXIMUM_MEDIA_DURATION_SECONDS <= 0:
        errors.append(
            "MAXIMUM_MEDIA_DURATION_SECONDS must be greater "
            "than zero."
        )

    if MAXIMUM_DOWNLOAD_SIZE_BYTES <= 0:
        errors.append(
            "MAXIMUM_DOWNLOAD_SIZE_BYTES must be greater "
            "than zero."
        )

    if WHISPER_BEAM_SIZE < 1:
        errors.append(
            "WHISPER_BEAM_SIZE must be at least 1."
        )

    if SHORT_AUDIO_THRESHOLD_SECONDS < 0:
        errors.append(
            "SHORT_AUDIO_THRESHOLD_SECONDS cannot be negative."
        )

    if MINIMUM_TRANSCRIPT_WORDS < 1:
        errors.append(
            "MINIMUM_TRANSCRIPT_WORDS must be at least 1."
        )

    if MINIMUM_LINGUISTIC_ANALYSIS_WORDS < 1:
        errors.append(
            "MINIMUM_LINGUISTIC_ANALYSIS_WORDS must be at least 1."
        )

    if not (
        0.0
        <= MINIMUM_AVERAGE_WORD_PROBABILITY
        <= 1.0
    ):
        errors.append(
            "MINIMUM_AVERAGE_WORD_PROBABILITY must be "
            "between 0 and 1."
        )

    if not (
        0.0
        <= MINIMUM_ACCENT_CONFIDENCE
        <= 1.0
    ):
        errors.append(
            "MINIMUM_ACCENT_CONFIDENCE must be between 0 and 1."
        )

    if not (
        0.0
        <= MINIMUM_ACCENT_SCORE_MARGIN
        <= 1.0
    ):
        errors.append(
            "MINIMUM_ACCENT_SCORE_MARGIN must be between 0 and 1."
        )

    if MINIMUM_ACCENT_SPEECH_SECONDS < 0:
        errors.append(
            "MINIMUM_ACCENT_SPEECH_SECONDS cannot be negative."
        )

    if (
        RECOMMENDED_ACCENT_SPEECH_SECONDS
        < MINIMUM_ACCENT_SPEECH_SECONDS
    ):
        errors.append(
            "RECOMMENDED_ACCENT_SPEECH_SECONDS cannot be lower "
            "than MINIMUM_ACCENT_SPEECH_SECONDS."
        )

    evidence_weight_total = (
        AUDIO_EVIDENCE_WEIGHT
        + LINGUISTIC_EVIDENCE_WEIGHT
    )

    if abs(evidence_weight_total - 1.0) > 0.0001:
        errors.append(
            "AUDIO_EVIDENCE_WEIGHT and "
            "LINGUISTIC_EVIDENCE_WEIGHT must add up to 1.0."
        )

    if not OLLAMA_MODEL_NAME.strip():
        errors.append(
            "OLLAMA_MODEL_NAME cannot be empty."
        )

    if not OLLAMA_BASE_URL.strip():
        errors.append(
            "OLLAMA_BASE_URL cannot be empty."
        )

    if OLLAMA_NUM_CTX < 512:
        errors.append(
            "OLLAMA_NUM_CTX should be at least 512."
        )

    if OLLAMA_REQUEST_TIMEOUT_SECONDS <= 0:
        errors.append(
            "OLLAMA_REQUEST_TIMEOUT_SECONDS must be greater "
            "than zero."
        )

    if check_model_files:
        required_whisper_files = [
            WHISPER_MODEL_DIR / "config.json",
            WHISPER_MODEL_DIR / "model.bin",
            WHISPER_MODEL_DIR / "tokenizer.json",
        ]

        missing_whisper_files = [
            str(file_path)
            for file_path in required_whisper_files
            if not file_path.is_file()
        ]

        if missing_whisper_files:
            formatted_missing_files = "\n".join(
                f"    - {file_path}"
                for file_path in missing_whisper_files
            )

            errors.append(
                "The local Faster-Whisper model is incomplete. "
                "Missing files:\n"
                f"{formatted_missing_files}"
            )

    if errors:
        formatted_errors = "\n".join(
            f"  - {error}"
            for error in errors
        )

        raise ValueError(
            "Invalid common configuration:\n"
            f"{formatted_errors}"
        )


# Validate constant relationships on import.
#
# Model files are not checked automatically because the settings module
# must remain importable by agents that do not use Faster-Whisper.
validate_common_settings(
    check_model_files=False,
)
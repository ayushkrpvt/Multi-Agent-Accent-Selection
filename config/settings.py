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

# Reduced context size to prevent memory issues.
OLLAMA_NUM_CTX = int(
    os.getenv(
        "OLLAMA_NUM_CTX",
        "2048",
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

# Minimum actual speech duration required for classification.
MINIMUM_ACCENT_SPEECH_SECONDS = 10.0

# Preferred duration for a more reliable accent prediction.
RECOMMENDED_ACCENT_SPEECH_SECONDS = 30.0

# Prediction is accepted only when the highest classifier score reaches
# this threshold.
MINIMUM_ACCENT_CONFIDENCE = 0.60

# Difference required between the highest and second-highest scores.
MINIMUM_ACCENT_SCORE_MARGIN = 0.15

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
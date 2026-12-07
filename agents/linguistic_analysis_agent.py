from __future__ import annotations
import json
import logging
from typing import Any, Dict
from config.settings import (
    LINGUISTIC_ANALYSIS_AGENT_NAME,
    OLLAMA_MODEL_NAME,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_SKIPPED,
)
from schemas.linguistic_analysis_schema import (
    LinguisticAnalysisResult,
)
from tools.linguistic_analysis_tools import (
    ground_linguistic_analysis,
    invoke_linguistic_analysis,
    validate_linguistic_input,
)


logger = logging.getLogger(__name__)


def create_empty_analysis(
    error_message: str,
) -> Dict[str, Any]:
    """
    Create a consistent result when Agent 3 is skipped
    or fails.
    """

    return {
        "agent": LINGUISTIC_ANALYSIS_AGENT_NAME,

        "model_provider": "ollama",

        "model_name": OLLAMA_MODEL_NAME,

        "transcript_source":
            "validated_agent_2_transcript",

        "word_count": 0,

        "summary": "",

        "vocabulary_analysis": {
            "lexical_register": "unclear",
            "features": [],
        },

        "grammar_analysis": {
            "sentence_complexity":
                "unclear",
            "features": [],
        },

        "regional_phrases": [],

        "idioms": [],

        "discourse_features": [],

        "limitations": [
            error_message,
        ],

        "rejected_ungrounded_features":
            [],

        "classification_performed":
            False,
    }


def linguistic_analysis_agent(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Agent 3: Linguistic Analysis Agent

    Inputs:
        Agent 2 validated transcript

    Responsibilities:
        - vocabulary analysis
        - grammar analysis
        - regional phrase detection
        - idiom detection
        - discourse feature detection

    Explicitly does NOT:
        - predict accent
        - rank accents
        - classify speakers
    """

    try:
        # ==================================================
        # Validate Agent 2 output
        # ==================================================

        transcript, word_count = (
            validate_linguistic_input(
                state
            )
        )

        logger.info(
            "Agent 3 processing transcript "
            "containing %s words.",
            word_count,
        )

        # ==================================================
        # Ollama linguistic analysis
        # ==================================================

        llm_analysis = (
            invoke_linguistic_analysis(
                transcript=transcript,
            )
        )

        # ==================================================
        # Grounding validation
        # ==================================================

        grounded_analysis = (
            ground_linguistic_analysis(
                analysis=llm_analysis,
                transcript=transcript,
            )
        )

        # ==================================================
        # Build final result
        # ==================================================

        result = {
            "agent":
                LINGUISTIC_ANALYSIS_AGENT_NAME,

            "model_provider":
                "ollama",

            "model_name":
                OLLAMA_MODEL_NAME,

            "transcript_source":
                "validated_agent_2_transcript",

            "word_count":
                word_count,

            **grounded_analysis,

            "classification_performed":
                False,
        }

        validated_result = (
            LinguisticAnalysisResult
            .model_validate(
                result
            )
        )

        logger.info(
            "Agent 3 completed successfully. "
            "Vocabulary=%s | "
            "Grammar=%s | "
            "Regional=%s | "
            "Idioms=%s | "
            "Discourse=%s",
            len(
                validated_result
                .vocabulary_analysis
                .features
            ),
            len(
                validated_result
                .grammar_analysis
                .features
            ),
            len(
                validated_result
                .regional_phrases
            ),
            len(
                validated_result
                .idioms
            ),
            len(
                validated_result
                .discourse_features
            ),
        )

        return {
            "linguistic_analysis":
                validated_result.model_dump(),

            "linguistic_analysis_status":
                STATUS_COMPLETED,

            "linguistic_analysis_error":
                None,

            "linguistic_model_provider":
                "ollama",

            "linguistic_model_name":
                OLLAMA_MODEL_NAME,
        }

    except ValueError as exc:

        error_message = str(exc)

        logger.warning(
            "Agent 3 skipped: %s",
            error_message,
        )

        return {
            "linguistic_analysis":
                create_empty_analysis(
                    error_message
                ),

            "linguistic_analysis_status":
                STATUS_SKIPPED,

            "linguistic_analysis_error":
                error_message,

            "linguistic_model_provider":
                "ollama",

            "linguistic_model_name":
                OLLAMA_MODEL_NAME,
        }

    except Exception as exc:

        error_message = (
            "Linguistic Analysis Agent failed: "
            f"{exc}"
        )

        logger.exception(
            error_message
        )

        return {
            "linguistic_analysis":
                create_empty_analysis(
                    error_message
                ),

            "linguistic_analysis_status":
                STATUS_FAILED,

            "linguistic_analysis_error":
                error_message,

            "linguistic_model_provider":
                "ollama",

            "linguistic_model_name":
                OLLAMA_MODEL_NAME,
        }


if __name__ == "__main__":

    sample_state: Dict[str, Any] = {
        "run_id":
            "test_youtube_001",

        "speech_to_text_status":
            "completed",

        "speech_detected":
            True,

        "transcript": (
            "It's so cold today. "
            "Yes, it's a bit chilly. "
            "It's 25 degrees. "
            "What would that be in England? "
            "Oh, minus something. "
            "But how did you know "
            "I was English? Well, "
            "I could tell by your accent. "
            "Oh."
        ),
    }

    output = (
        linguistic_analysis_agent(
            sample_state
        )
    )

    print(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        )
    )
from __future__ import annotations

from typing import Any, Dict

from tools.validation_tools import (
    invoke_validation_agent,
)


AGENT_NAME = "validation_agent"


def validation_agent(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Agent 5

    Critic / Validation Agent
    """

    try:
        accent_result = state.get(
            "accent_classification",
            {},
        )

        linguistic_analysis = state.get(
            "linguistic_analysis",
            {},
        )

        validation_input = {
            "audio_duration_seconds":
                state.get(
                    "audio_duration_seconds"
                ),

            "transcript":
                state.get(
                    "transcript"
                ),

            "linguistic_analysis":
                linguistic_analysis,

            "predicted_accent":
                accent_result.get(
                    "predicted_accent"
                ),

            "score_margin":
                accent_result.get(
                    "score_margin"
                ),

            "top_predictions":
                accent_result.get(
                    "top_predictions"
                ),
        }

        validation_result = (
            invoke_validation_agent(
                validation_input
            )
        )

        return {
            "validation_result":
                validation_result.model_dump(),

            "validation_status":
                "completed",

            "validation_error":
                None,

            "final_result_approved":
                validation_result.approved,

            "accent_classification_valid":
                validation_result.approved,
        }

    except Exception as exc:

        return {
            "validation_result": {
                "agent":
                    AGENT_NAME,

                "approved":
                    False,

                "reasoning":
                    str(exc),
            },

            "validation_status":
                "failed",

            "validation_error":
                str(exc),

            "final_result_approved":
                False,

            "accent_classification_valid":
                False,
        }
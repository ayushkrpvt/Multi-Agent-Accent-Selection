from __future__ import annotations

from typing import Any, Dict

from tools.reporting_tools import (
    generate_report,
)

AGENT_NAME = "reporting_agent"


def reporting_agent(
    state: Dict[str, Any],
) -> Dict[str, Any]:

    try:

        linguistic_analysis = state.get(
            "linguistic_analysis",
            {},
        )

        accent_classification = state.get(
            "accent_classification",
            {},
        )

        validation_result = state.get(
            "validation_result",
            {},
        )

        workflow_data = {
            "video_title": state.get(
                "video_title"
            ),

            "audio_duration_seconds":
                state.get(
                    "audio_duration_seconds"
                ),

            "detected_language":
                state.get(
                    "detected_language"
                ),

            # Send only a preview, not full transcript
            "transcript_preview":
                (
                    state.get(
                        "transcript",
                        "",
                    )[:1500]
                ),

            # Agent 3 summary only
            "linguistic_summary":
                linguistic_analysis.get(
                    "summary"
                ),

            "lexical_register":
                linguistic_analysis.get(
                    "vocabulary_analysis",
                    {},
                ).get(
                    "lexical_register"
                ),

            "sentence_complexity":
                linguistic_analysis.get(
                    "grammar_analysis",
                    {},
                ).get(
                    "sentence_complexity"
                ),

            "idioms":
                linguistic_analysis.get(
                    "idioms",
                    []
                ),

            "regional_phrases":
                linguistic_analysis.get(
                    "regional_phrases",
                    []
                ),

            "discourse_features":
                linguistic_analysis.get(
                    "discourse_features",
                    []
                ),

            # Agent 4
            "predicted_accent":
                accent_classification.get(
                    "predicted_accent"
                ),

            "model_score":
                accent_classification.get(
                    "model_score"
                ),

            "score_margin":
                accent_classification.get(
                    "score_margin"
                ),

            "top_predictions":
                accent_classification.get(
                    "top_predictions",
                    [],
                ),

            # Agent 5
            "approved":
                validation_result.get(
                    "approved"
                ),

            "evidence_strength":
                validation_result.get(
                    "evidence_strength"
                ),

            "supporting_evidence":
                validation_result.get(
                    "supporting_evidence",
                    [],
                ),

            "conflicting_evidence":
                validation_result.get(
                    "conflicting_evidence",
                    [],
                ),

            "alternative_hypotheses":
                validation_result.get(
                    "alternative_hypotheses",
                    [],
                ),

            "reasoning":
                validation_result.get(
                    "reasoning"
                ),
        }

        report = generate_report(
            workflow_data
        )

        if not report:
            raise ValueError(
                "Generated report is empty."
            )

        return {
            "final_report": report,

            "reporting_status":
                "completed",

            "reporting_error":
                None,
        }

    except Exception as exc:

        return {
            "final_report": "",

            "reporting_status":
                "failed",

            "reporting_error":
                str(exc),
        }
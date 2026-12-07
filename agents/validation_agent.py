from __future__ import annotations

import logging
from typing import Any, Dict

from tools.validation_tools import validate_prediction

logger = logging.getLogger(__name__)

AGENT_NAME = "validation_agent"


def validation_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agent 5: Validation / Critic Agent

    1. Runs evidence checks in Python: speech duration, model confidence,
       margin over the runner-up, segment consistency, linguistic
       agreement, transcript quality, audio-vs-combined ranking.
    2. Refines the confidence score using those checks.
    3. Ollama reviews the checks as a critic: verdict, reasoning,
       extra concerns and alternative accent hypotheses.
    4. Final decision: rule-based; the critic can only make it stricter.
    """

    try:
        result = validate_prediction(state)

        return {
            "validation_result": result.model_dump(),
            "validation_status": "completed",
            "validation_error": None,
            "final_result_approved": result.approved,
            "accent_classification_valid": result.approved,
            "confidence_adjustment": result.confidence_adjustment,
            "evidence_strength": result.evidence_strength,
        }

    except Exception as exc:
        logger.exception("Validation Agent failed")
        return {
            "validation_result": {
                "agent": AGENT_NAME,
                "approved": False,
                "reasoning": str(exc),
            },
            "validation_status": "failed",
            "validation_error": str(exc),
            "final_result_approved": False,
            "accent_classification_valid": False,
        }

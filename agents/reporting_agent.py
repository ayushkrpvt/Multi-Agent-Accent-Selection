from __future__ import annotations

import logging
from typing import Any, Dict

from tools.reporting_tools import generate_report

logger = logging.getLogger(__name__)

AGENT_NAME = "reporting_agent"


def reporting_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agent 6: Final Reporting Agent

    Builds `report_data` (facts and tables from the workflow state), asks
    Ollama for the narrative sections, and renders the Markdown report.
    The PDF export uses the same `report_data`.
    """

    try:
        data = generate_report(state)

        return {
            "final_report": data["markdown"],
            "report_data": data,
            "reporting_status": "completed",
            "reporting_error": None,
        }

    except Exception as exc:
        logger.exception("Reporting Agent failed")
        return {
            "final_report": "",
            "report_data": {},
            "reporting_status": "failed",
            "reporting_error": str(exc),
        }

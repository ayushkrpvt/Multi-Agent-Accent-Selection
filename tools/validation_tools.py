from __future__ import annotations

import json

from config.settings import PROJECT_ROOT
from pydantic import ValidationError

from schemas.validation_schema import (
    ValidationResult,
)

from tools.ollama_tools import (
    get_local_llm,
)

PROMPT_PATH = (
    PROJECT_ROOT
    / "prompts"
    / "validation_prompt.txt"
)


def load_validation_prompt(
    validation_input: dict,
) -> str:
    """
    Load validation prompt and inject workflow data.
    """

    prompt_template = (
        PROMPT_PATH
        .read_text(
            encoding="utf-8"
        )
        .strip()
    )

    return prompt_template.replace(
        "{validation_input}",
        json.dumps(
            validation_input,
            indent=2,
            ensure_ascii=False,
        ),
    )


def invoke_validation_agent(
    validation_input: dict,
) -> ValidationResult:
    """
    Ask Ollama to validate
    the accent classification.
    """

    prompt = load_validation_prompt(
        validation_input
    )

    response = get_local_llm().bind(
        format="json"
    ).invoke(
        prompt,
    )
    response_text = str(
        response.content
    ).strip()

    print(
        "\n===== VALIDATION RESPONSE ====="
    )
    print(response_text)
    print(
        "===============================\n"
    )

    try:
        parsed_response = json.loads(
            response_text
        )

        if not isinstance(parsed_response, dict):
            raise TypeError(
                "Validation response must be a JSON object."
            )

        for field in (
            "supporting_evidence",
            "conflicting_evidence",
        ):
            evidence = parsed_response.get(field)

            if isinstance(evidence, list):
                parsed_response[field] = [
                    (
                        str(item["item"])
                        if isinstance(item, dict)
                        and "item" in item
                        else str(item)
                    )
                    for item in evidence
                ]

        parsed_response.setdefault(
            "evidence_strength",
            "moderate",
        )
        parsed_response.setdefault(
            "confidence_adjustment",
            "maintain",
        )
        parsed_response.setdefault(
            "supporting_evidence",
            [],
        )
        parsed_response.setdefault(
            "conflicting_evidence",
            [],
        )
        parsed_response.setdefault(
            "alternative_hypotheses",
            [],
        )
        if "reasoning" not in parsed_response:
            parsed_response["reasoning"] = parsed_response.get(
                "reason",
                "No reasoning supplied.",
            )

        return ValidationResult.model_validate(
            parsed_response
        )

    except (json.JSONDecodeError, TypeError, ValidationError) as exc:

        raise RuntimeError(
            f"""
Validation Agent returned invalid JSON.

Response:

{response_text}
"""
        ) from exc
from __future__ import annotations

import json

from langchain_core.messages import HumanMessage

from config.settings import (
    PROJECT_ROOT,
)

from tools.ollama_tools import (
    get_local_llm,
)

PROMPT_PATH = (
    PROJECT_ROOT
    / "prompts"
    / "reporting_prompt.txt"
)


def load_reporting_prompt(
    workflow_data: dict,
) -> str:
    """
    Load the reporting prompt and inject the
    workflow data.
    """

    template = (
        PROMPT_PATH
        .read_text(
            encoding="utf-8"
        )
        .strip()
    )

    return template.replace(
        "{workflow_data}",
        json.dumps(
            workflow_data,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
    )


def generate_report(
    workflow_data: dict,
) -> str:
    """
    Generate the final human-readable report
    using Ollama.
    """

    prompt = load_reporting_prompt(
        workflow_data
    )

    llm = get_local_llm()

    response = llm.invoke(
        [
            HumanMessage(
                content=prompt
            )
        ]
    )

    report = str(
        response.content
    ).strip()

    print(
        "\n========== REPORT RESPONSE ==========\n"
    )
    print(report)
    print(
        "\n=====================================\n"
    )

    if not report:
        raise ValueError(
            "Ollama returned an empty report."
        )

    return report
from __future__ import annotations

import json

from graph.workflow import run_workflow


def main() -> None:
    """
    Test Agents 1, 2, 3, and 4 through LangGraph.
    """

    print(
        "\n========== WORKFLOW STARTED =========="
    )

    final_state = run_workflow(
        video_url=(
            "https://www.youtube.com/watch?v=7APWfTucDQ4"
        ),
        run_id="test_2",
    )

    print(
        "\n========== WORKFLOW FINISHED =========="
    )

    print(
        json.dumps(
            final_state,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )
if __name__ == "__main__":
    main()
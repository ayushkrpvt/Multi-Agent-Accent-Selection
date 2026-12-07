import argparse
import json
from pathlib import Path

from agents.video_processing_agent import (
    video_processing_agent,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the Video Processing Agent."
    )

    parser.add_argument(
        "--url",
        required=True,
        help="Public YouTube, Loom or direct media URL.",
    )

    arguments = parser.parse_args()

    initial_state = {
        "video_url": arguments.url,
        "trace": [],
        "errors": [],
    }

    result = video_processing_agent(
        initial_state
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    video_result = result.get(
        "video_processing",
        {},
    )

    if video_result.get("status") == "success":
        audio_path = Path(
            video_result["audio_path"]
        )

        print("\nVideo Processing Agent succeeded.")
        print(f"Audio file: {audio_path.resolve()}")
        print(
            "Duration: "
            f"{video_result['duration_seconds']} seconds"
        )
        print(
            "Sample rate: "
            f"{video_result['sample_rate']} Hz"
        )
        print(
            "Channels: "
            f"{video_result['channels']}"
        )
    else:
        print("\nVideo Processing Agent failed.")
        print(
            "Error code: "
            f"{video_result.get('error_code')}"
        )
        print(
            "Error: "
            f"{video_result.get('error_message')}"
        )


if __name__ == "__main__":
    main()
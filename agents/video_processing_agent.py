from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4
from schemas.video_schema import VideoProcessingResult
from tools.audio_converter import (AudioConversionError,convert_to_normalized_wav,inspect_audio,)
from tools.url_validator import (URLValidationError,validate_public_media_url,)
from tools.video_downloader import (MediaDownloadError,download_media,)


def create_run_id() -> str:
    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    random_suffix = uuid4().hex[:8]

    return f"{timestamp}_{random_suffix}"


def _trace_entry(
    status: str,
    message: str,
) -> dict[str, str]:
    return {
        "agent": "video_processing_agent",
        "status": status,
        "message": message,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }


def video_processing_agent(
    state: dict[str, Any],
) -> dict[str, Any]:
    video_url = str(
        state.get("video_url", "")
    ).strip()

    run_id = (
        state.get("run_id")
        or create_run_id()
    )

    trace = list(state.get("trace", []))

    if not video_url:
        result = VideoProcessingResult.model_validate(
            {
                "status": "failed",
                "run_id": run_id,
                "original_url": video_url,
                "error_code": "MISSING_URL",
                "error_message": "No video URL was provided.",
            }
        )

        trace.append(
            _trace_entry(
                status="failed",
                message="No video URL was provided.",
            )
        )

        return {
            "run_id": run_id,
            "video_processing": result.model_dump(),
            "errors": [
                result.error_message,
            ],
            "trace": trace,
        }

    try:
        trace.append(
            _trace_entry(
                status="running",
                message="Validating the public media URL.",
            )
        )

        url_result = validate_public_media_url(
            video_url
        )

        download_dir = (
            Path("data")
            / "downloads"
            / run_id
        )

        audio_dir = (
            Path("data")
            / "audio"
            / run_id
        )

        trace.append(
            _trace_entry(
                status="running",
                message="Inspecting and downloading the media.",
            )
        )

        download_result = download_media(
            url=video_url,
            output_dir=download_dir,
            max_duration_seconds=600,
            max_file_size_mb=250,
        )

        audio_path = (
            audio_dir
            / "normalized_audio.wav"
        )

        trace.append(
            _trace_entry(
                status="running",
                message=(
                    "Converting media to 16 kHz mono WAV."
                ),
            )
        )

        convert_to_normalized_wav(
            media_path=download_result["media_path"],
            output_path=audio_path,
        )

        audio_metadata = inspect_audio(
            audio_path
        )

        result = VideoProcessingResult.model_validate(
            {
                "status": "success",
                "run_id": run_id,
                "source_type": url_result["source_type"],
                "original_url": video_url,
                "title": download_result.get("title"),
                "uploader": download_result.get("uploader"),
                "media_path": str(
                    download_result["media_path"]
                ),
                "audio_path": str(audio_path),
                "duration_seconds": audio_metadata[
                    "duration_seconds"
                ],
                "sample_rate": audio_metadata[
                    "sample_rate"
                ],
                "channels": audio_metadata[
                    "channels"
                ],
                "file_size_bytes": audio_metadata[
                    "file_size_bytes"
                ],
            }
        )

        trace.append(
            _trace_entry(
                status="success",
                message=(
                    "Media downloaded and audio prepared "
                    "successfully."
                ),
            )
        )

        return {
            "run_id": run_id,
            "video_processing": result.model_dump(),
            "audio_path": str(audio_path),
            "trace": trace,
        }

    except URLValidationError as exc:
        error_code = "INVALID_OR_UNSAFE_URL"
        error_message = str(exc)

    except MediaDownloadError as exc:
        error_code = "MEDIA_DOWNLOAD_FAILED"
        error_message = str(exc)

    except AudioConversionError as exc:
        error_code = "AUDIO_CONVERSION_FAILED"
        error_message = str(exc)

    except Exception as exc:
        error_code = "VIDEO_PROCESSING_FAILED"
        error_message = (
            "An unexpected video processing error occurred: "
            f"{exc}"
        )

    result = VideoProcessingResult.model_validate(
        {
            "status": "failed",
            "run_id": run_id,
            "original_url": video_url,
            "error_code": error_code,
            "error_message": error_message,
        }
    )

    trace.append(
        _trace_entry(
            status="failed",
            message=error_message,
        )
    )

    existing_errors = list(
        state.get("errors", [])
    )
    existing_errors.append(error_message)

    return {
        "run_id": run_id,
        "video_processing": result.model_dump(),
        "errors": existing_errors,
        "trace": trace,
    }
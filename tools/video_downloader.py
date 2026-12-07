from pathlib import Path
from typing import Any

import yt_dlp


class MediaDownloadError(RuntimeError):
    """Raised when media downloading fails."""


def inspect_media(
    url: str,
    max_duration_seconds: int = 600,
) -> dict[str, Any]:

    inspect_options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 30,
    }

    try:
        with yt_dlp.YoutubeDL(inspect_options) as downloader:
            information = downloader.extract_info(
                url,
                download=False,
            )

    except yt_dlp.utils.DownloadError as exc:
        raise MediaDownloadError(
            f"Unable to inspect the media URL: {exc}"
        ) from exc

    if not information:
        raise MediaDownloadError(
            "No media information was returned."
        )

    if information.get("_type") == "playlist":
        raise MediaDownloadError(
            "Playlist URLs are not supported. "
            "Provide one video URL."
        )

    duration = information.get("duration")

    if duration is None:
        raise MediaDownloadError(
            "Unable to determine media duration."
        )

    duration = float(duration)

    if duration <= 0:
        raise MediaDownloadError(
            "The media duration is invalid."
        )

    if duration > max_duration_seconds:
        raise MediaDownloadError(
            "The media is too long. "
            f"Maximum duration is {max_duration_seconds} seconds."
        )

    return information


def _find_media_file(
    output_dir: Path,
) -> Path:

    ignored_extensions = {
        ".part",
        ".ytdl",
        ".json",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".description",
    }

    candidates = [
        file_path
        for file_path in output_dir.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() not in ignored_extensions
    ]

    if not candidates:
        raise MediaDownloadError(
            "yt-dlp completed, but no downloaded media file was found."
        )

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime,
    )


def download_media(
    url: str,
    output_dir: Path,
    max_duration_seconds: int = 600,
    max_file_size_mb: int = 250,
) -> dict[str, Any]:

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    media_info = inspect_media(
        url=url,
        max_duration_seconds=max_duration_seconds,
    )

    output_template = str(
        output_dir / "source.%(ext)s"
    )

    max_file_size_bytes = (
        max_file_size_mb * 1024 * 1024
    )

    download_options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,

        # Keep debugging enabled for now
        "quiet": False,
        "no_warnings": False,

        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
        "continuedl": True,
        "overwrites": True,
        "max_filesize": max_file_size_bytes,
    }

    try:
        with yt_dlp.YoutubeDL(download_options) as downloader:

            downloaded_info = downloader.extract_info(
                url,
                download=True,
            )

            try:
                downloaded_filename = (
                    downloader.prepare_filename(
                        downloaded_info
                    )
                )

                media_path = Path(
                    downloaded_filename
                )

            except Exception:
                media_path = None

    except yt_dlp.utils.DownloadError as exc:
        raise MediaDownloadError(
            f"Media download failed: {exc}"
        ) from exc

    if (
        media_path is None
        or not media_path.exists()
    ):

        print("\n=== FILES FOUND AFTER DOWNLOAD ===")

        for file_path in output_dir.iterdir():
            print(file_path)

        media_path = _find_media_file(
            output_dir
        )

    actual_size = media_path.stat().st_size

    if actual_size <= 0:

        media_path.unlink(
            missing_ok=True
        )

        raise MediaDownloadError(
            "The downloaded media file is empty."
        )

    if actual_size > max_file_size_bytes:

        media_path.unlink(
            missing_ok=True
        )

        raise MediaDownloadError(
            f"The downloaded file exceeds "
            f"{max_file_size_mb} MB."
        )

    duration = (
        downloaded_info.get("duration")
        or media_info.get("duration")
        or 0
    )

    return {
        "media_path": media_path,
        "title": (
            downloaded_info.get("title")
            or media_info.get("title")
        ),
        "uploader": (
            downloaded_info.get("uploader")
            or media_info.get("uploader")
        ),
        "duration_seconds": float(duration),
        "file_size_bytes": actual_size,
        "extractor": (
            downloaded_info.get("extractor_key")
            or media_info.get("extractor_key")
        ),
    }
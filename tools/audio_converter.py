import subprocess
from pathlib import Path
from typing import Any
import imageio_ffmpeg
import soundfile as sf


class AudioConversionError(RuntimeError):
    """Raised when audio conversion or validation fails."""


def get_ffmpeg_path() -> str:
    """
    Return the FFmpeg executable bundled with imageio-ffmpeg.
    """
    try:
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise AudioConversionError(
            "Unable to locate the bundled FFmpeg executable."
        ) from exc

    if not Path(ffmpeg_path).exists():
        raise AudioConversionError(
            f"Bundled FFmpeg executable not found: {ffmpeg_path}"
        )

    return ffmpeg_path


def convert_to_normalized_wav(
    media_path: Path,
    output_path: Path,
) -> Path:
    """
    Convert media into a 16 kHz, mono, PCM 16-bit WAV file.
    """
    media_path = Path(media_path)
    output_path = Path(output_path)

    if not media_path.exists():
        raise AudioConversionError(
            f"Input media file does not exist: {media_path}"
        )

    if not media_path.is_file():
        raise AudioConversionError(
            f"Input media path is not a file: {media_path}"
        )

    if media_path.stat().st_size <= 0:
        raise AudioConversionError(
            "Input media file is empty."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ffmpeg_path = get_ffmpeg_path()

    command = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        output_path.unlink(missing_ok=True)

        raise AudioConversionError(
            "Audio conversion exceeded the five-minute limit."
        ) from exc

    except OSError as exc:
        output_path.unlink(missing_ok=True)

        raise AudioConversionError(
            f"Unable to start bundled FFmpeg: {exc}"
        ) from exc

    if completed.returncode != 0:
        output_path.unlink(missing_ok=True)

        error_message = (
            completed.stderr.strip()
            or "Unknown audio conversion error."
        )

        raise AudioConversionError(
            f"Audio conversion failed: {error_message}"
        )

    if not output_path.exists():
        raise AudioConversionError(
            "Conversion completed but no WAV file was created."
        )

    if output_path.stat().st_size <= 44:
        output_path.unlink(missing_ok=True)

        raise AudioConversionError(
            "The generated WAV file is empty or invalid."
        )

    return output_path


def inspect_audio(
    audio_path: Path,
) -> dict[str, Any]:
    """
    Validate the generated WAV with soundfile.

    This replaces ffprobe, so no system FFmpeg installation
    or Windows PATH configuration is required.
    """
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise AudioConversionError(
            f"Audio file does not exist: {audio_path}"
        )

    try:
        metadata = sf.info(str(audio_path))
    except Exception as exc:
        raise AudioConversionError(
            f"Unable to inspect the generated WAV: {exc}"
        ) from exc

    sample_rate = int(metadata.samplerate)
    channels = int(metadata.channels)
    duration_seconds = float(metadata.duration)

    if metadata.format != "WAV":
        raise AudioConversionError(
            f"Expected WAV format, received {metadata.format}."
        )

    if sample_rate != 16000:
        raise AudioConversionError(
            f"Expected 16000 Hz, received {sample_rate} Hz."
        )

    if channels != 1:
        raise AudioConversionError(
            f"Expected mono audio, received {channels} channels."
        )

    if duration_seconds <= 0:
        raise AudioConversionError(
            "The generated audio has an invalid duration."
        )

    return {
        "duration_seconds": round(duration_seconds, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "codec_name": metadata.subtype,
        "file_size_bytes": audio_path.stat().st_size,
    }
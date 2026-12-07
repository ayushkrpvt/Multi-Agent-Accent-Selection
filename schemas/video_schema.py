from typing import Literal, Optional
from pydantic import BaseModel, Field


class VideoProcessingResult(BaseModel):
    status: Literal["success", "failed"]
    run_id: str
    source_type: Optional[str] = None
    original_url: str
    title: Optional[str] = None
    uploader: Optional[str] = None
    media_path: Optional[str] = None
    audio_path: Optional[str] = None
    duration_seconds: Optional[float] = Field(
        default=None,
        ge=0,
    )
    sample_rate: Optional[int] = Field(
        default=None,
        ge=1,
    )
    channels: Optional[int] = Field(
        default=None,
        ge=1,
    )
    file_size_bytes: Optional[int] = Field(
        default=None,
        ge=0,
    )
    error_code: Optional[str] = None
    error_message: Optional[str] = None
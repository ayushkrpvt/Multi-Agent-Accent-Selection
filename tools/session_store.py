"""
Stores each completed analysis as JSON in data/outputs/sessions/ so the
Streamlit sidebar can list and reopen recent sessions (link + report),
even after the app is restarted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import OUTPUTS_DIR

SESSIONS_DIR = OUTPUTS_DIR / "sessions"
MAX_SESSIONS = 30


def _safe_id(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", run_id)[:80]


def _slim(state: Dict[str, Any]) -> Dict[str, Any]:
    """Drop word-level timestamps (large) before saving."""

    slim = dict(state)
    segments = []
    for segment in state.get("transcription_segments") or []:
        if isinstance(segment, dict):
            segments.append({k: v for k, v in segment.items() if k != "words"})
    slim["transcription_segments"] = segments
    return slim


def save_session(state: Dict[str, Any]) -> Optional[Path]:
    run_id = state.get("run_id")
    if not run_id:
        return None
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SESSIONS_DIR / f"{_safe_id(str(run_id))}.json"
    path.write_text(json.dumps(_slim(state), default=str, ensure_ascii=False), encoding="utf-8")
    _prune()
    return path


def _prune() -> None:
    files = sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[MAX_SESSIONS:]:
        old.unlink(missing_ok=True)


def list_sessions(limit: int = 15) -> List[Dict[str, Any]]:
    """Newest first: run_id, title, url, accent, approved, status, when."""

    if not SESSIONS_DIR.is_dir():
        return []

    sessions = []
    files = sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files[:limit]:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        sessions.append(
            {
                "run_id": state.get("run_id") or path.stem,
                "title": state.get("video_title") or state.get("video_url") or path.stem,
                "url": state.get("original_url") or state.get("video_url"),
                "accent": (state.get("accent_classification") or {}).get("predicted_accent_display")
                or state.get("predicted_accent"),
                "approved": state.get("final_result_approved"),
                "status": state.get("workflow_status"),
                "when": (state.get("started_at") or "")[:16].replace("T", " "),
                "path": str(path),
            }
        )
    return sessions


def load_session(run_id: str) -> Optional[Dict[str, Any]]:
    path = SESSIONS_DIR / f"{_safe_id(run_id)}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def delete_all_sessions() -> int:
    if not SESSIONS_DIR.is_dir():
        return 0
    count = 0
    for path in SESSIONS_DIR.glob("*.json"):
        path.unlink(missing_ok=True)
        count += 1
    return count

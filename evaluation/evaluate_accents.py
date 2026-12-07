"""
Accent evaluation over a list of YouTube clips.

For each row of evaluation/accent_test_videos.csv:
  1. downloads only the clip [start, end] (yt-dlp) and converts it to 16 kHz WAV,
  2. runs Agent 2 (Faster-Whisper), Agent 3 (linguistic, Ollama) and
     Agent 4 (SpeechBrain accent classification),
  3. records the audio-only and final (audio + linguistic) predictions.

Results: evaluation/results/accent_results.csv and accent_results.md

Run from the project root:
    python -m evaluation.evaluate_accents             # full (with Agent 3)
    python -m evaluation.evaluate_accents --no-llm    # audio only, faster
    python -m evaluation.evaluate_accents --only bermuda,wales
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from agents.accent_classification_agent import accent_classification_agent
from agents.linguistic_analysis_agent import linguistic_analysis_agent
from agents.speech_to_text_agent import speech_to_text_agent
from config.settings import PROJECT_ROOT, accent_display_name
from tools.audio_converter import get_ffmpeg_path

MANIFEST = PROJECT_ROOT / "evaluation" / "accent_test_videos.csv"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
CACHE_DIR = PROJECT_ROOT / "evaluation" / "cache"


def download_clip(video_id: str, start: float, end: float, folder: Path) -> Path:
    """Download the audio stream, then cut [start, end] to 16 kHz mono WAV."""

    import subprocess

    import yt_dlp

    options = {
        "format": "bestaudio[filesize<120M]/bestaudio/best",
        "outtmpl": str(folder / "source.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])

    sources = [p for p in folder.iterdir() if p.name.startswith("source.")]
    if not sources:
        raise RuntimeError("Download produced no file.")

    wav = folder / "audio.wav"
    subprocess.run(
        [get_ffmpeg_path(), "-y", "-loglevel", "error", "-ss", str(start), "-to", str(end),
         "-i", str(sources[0]), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav)],
        check=True,
    )
    return wav


def evaluate_row(row: Dict[str, str], use_llm: bool) -> Dict[str, Any]:
    folder = Path(tempfile.mkdtemp(prefix="accent_eval_"))
    started = time.perf_counter()
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached = CACHE_DIR / f"{row['video_id']}_{row['start']}_{row['end']}.wav"
        if not cached.is_file():
            wav = download_clip(row["video_id"], float(row["start"]), float(row["end"]), folder)
            shutil.copy(wav, cached)
        wav = cached

        state: Dict[str, Any] = {
            "run_id": f"eval_{row['video_id']}",
            "audio_path": str(wav),
            "video_processing_status": "success",
        }
        state.update(speech_to_text_agent(state))
        state["speech_detected"] = bool(state.get("transcript"))

        if use_llm:
            state.update(linguistic_analysis_agent(state))

        state.update(accent_classification_agent(state))
        accent = state.get("accent_classification") or {}
        if state.get("accent_classification_status") != "completed":
            raise RuntimeError(state.get("accent_classification_error"))

        audio_top3 = sorted(
            accent["top_predictions"], key=lambda p: -p["probability"]
        )[:3]
        expected = row["expected_accent"]
        ranked_audio = [p["accent"] for p in sorted(accent["top_predictions"], key=lambda p: -p["probability"])]

        return {
            **row,
            "url": f"https://www.youtube.com/watch?v={row['video_id']}&t={int(float(row['start']))}s",
            "audio_prediction": accent["audio_predicted_accent"],
            "audio_probability": accent["audio_probability"],
            "audio_top3": "; ".join(f"{p['accent']} {p['probability']:.0%}" for p in audio_top3),
            "expected_in_audio_top3": expected in ranked_audio[:3],
            "final_prediction": accent["predicted_accent"],
            "final_confidence": accent["confidence"],
            "confidence_level": accent["confidence_level"],
            "segment_votes": "; ".join(
                f"{k} {v}" for k, v in (accent.get("segment_analysis") or {}).get("votes", {}).items()
            ),
            "linguistic_signals": "; ".join(
                f"{k} {v}" for k, v in ((state.get("linguistic_analysis") or {}).get("variety_signals") or {}).items()
            ),
            "speech_seconds": accent.get("speech_seconds"),
            "audio_cosines": json.dumps(accent.get("all_audio_scores") or {}),
            "audio_correct": accent["audio_predicted_accent"] == expected,
            "final_correct": accent["predicted_accent"] == expected,
            "error": "",
            "seconds": round(time.perf_counter() - started, 1),
        }
    except Exception as exc:  # keep going with the other clips
        return {**row, "error": str(exc)[:200], "seconds": round(time.perf_counter() - started, 1)}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def write_markdown(results: List[Dict[str, Any]], path: Path) -> None:
    done = [r for r in results if not r.get("error")]
    lines = ["# Accent evaluation results", ""]
    if done:
        audio_ok = sum(bool(r["audio_correct"]) for r in done)
        final_ok = sum(bool(r["final_correct"]) for r in done)
        top3 = sum(bool(r["expected_in_audio_top3"]) for r in done)
        lines += [
            f"- Clips evaluated: {len(done)} (failed: {len(results) - len(done)})",
            f"- Audio model correct (top-1): {audio_ok}/{len(done)}",
            f"- Expected accent in audio top-3: {top3}/{len(done)}",
            f"- Final prediction correct (audio + linguistic): {final_ok}/{len(done)}",
            "",
        ]
    lines += [
        "| Expected | Speaker | Clip | Audio top-3 | Final prediction | Segment votes | OK |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("error"):
            lines.append(f"| {accent_display_name(r['expected_accent'])} | {r['speaker']} | "
                         f"[{r['video_id']}](https://youtu.be/{r['video_id']}) | error: {r['error'][:60]} | | | ❌ |")
            continue
        lines.append(
            f"| {accent_display_name(r['expected_accent'])} | {r['speaker']} | "
            f"[{r['start']}–{r['end']}s]({r['url']}) | {r['audio_top3']} | "
            f"{accent_display_name(r['final_prediction'])} {r['final_confidence']:.0%} | "
            f"{r['segment_votes']} | {'✅' if r['final_correct'] else ('🟡' if r['expected_in_audio_top3'] else '❌')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="skip Agent 3 (audio only)")
    parser.add_argument("--only", default="", help="comma-separated accents to evaluate")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--output", default="accent_results")
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.only:
        wanted = {a.strip() for a in args.only.split(",")}
        rows = [r for r in rows if r["expected_accent"] in wanted]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for index, row in enumerate(rows, 1):
        result = evaluate_row(row, use_llm=not args.no_llm)
        results.append(result)
        status = result.get("error") or (
            f"audio={result['audio_prediction']} final={result['final_prediction']} "
            f"({result['final_confidence']:.0%}) {'OK' if result['final_correct'] else 'MISS'}"
        )
        print(f"[{index}/{len(rows)}] {row['expected_accent']:14s} {row['speaker'][:22]:22s} {status}", flush=True)

        fields = sorted({key for r in results for key in r})
        with open(RESULTS_DIR / f"{args.output}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        write_markdown(results, RESULTS_DIR / f"{args.output}.md")

    print(f"\nResults: {RESULTS_DIR / (args.output + '.md')}")


if __name__ == "__main__":
    sys.exit(main())

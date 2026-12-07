"""
Agent 6 tools.

The report is built from a structured `report_data` dict:
  * facts, numbers and tables come straight from the workflow state
    (they can never be hallucinated);
  * the LLM writes only the narrative paragraphs (schema-constrained);
  * if the LLM fails, a template narrative is used, so a report is
    always produced.

The same `report_data` is used for the Markdown report in the UI and for
the PDF export (tools/pdf_report.py).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from config.settings import PROJECT_ROOT, accent_display_name
from schemas.reporting_schema import ReportNarrative
from tools.ollama_tools import invoke_structured

logger = logging.getLogger(__name__)

PROMPT_PATH = PROJECT_ROOT / "prompts" / "reporting_prompt.txt"


def _pct(value: Any) -> str:
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "N/A"


def _duration(seconds: Any) -> str:
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return "N/A"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


# =============================================================================
# Facts (deterministic)
# =============================================================================

def build_report_data(state: Dict[str, Any]) -> Dict[str, Any]:
    linguistic = state.get("linguistic_analysis") or {}
    accent = state.get("accent_classification") or {}
    validation = state.get("validation_result") or {}

    transcript = str(state.get("transcript") or "")

    linguistic_features: List[Dict[str, str]] = []
    for category, items in (
        ("Vocabulary", (linguistic.get("vocabulary_analysis") or {}).get("features", [])),
        ("Grammar", (linguistic.get("grammar_analysis") or {}).get("features", [])),
        ("Regional phrase", linguistic.get("regional_phrases", [])),
        ("Idiom", linguistic.get("idioms", [])),
        ("Discourse", linguistic.get("discourse_features", [])),
    ):
        for item in items or []:
            linguistic_features.append(
                {
                    "category": category,
                    "feature": item.get("feature_name", ""),
                    "evidence": item.get("evidence", ""),
                }
            )

    accent_clues = [
        {
            "clue": item.get("indicator", ""),
            "evidence": item.get("evidence", ""),
            "variety": item.get("associated_variety", ""),
            "strength": item.get("strength", ""),
            "source": "Language model",
        }
        for item in linguistic.get("accent_indicators", []) or []
    ] + [
        {
            "clue": f"Regional word '{item.get('term')}'",
            "evidence": item.get("evidence", ""),
            "variety": item.get("associated_variety", ""),
            "strength": "weak" if item.get("ambiguous") else "moderate",
            "source": "Lexicon",
        }
        for item in linguistic.get("lexicon_matches", []) or []
    ]

    return {
        "title": "Accent Analysis Report",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "run_id": state.get("run_id"),
        "video": {
            "title": state.get("video_title") or "Unknown title",
            "uploader": state.get("video_uploader") or "Unknown",
            "url": state.get("original_url") or state.get("video_url"),
            "duration": _duration(state.get("audio_duration_seconds")),
        },
        "speech": {
            "language": (state.get("detected_language") or "unknown").upper(),
            "language_probability": state.get("language_probability"),
            "word_count": linguistic.get("word_count")
            or len(transcript.split()),
            "speech_seconds": accent.get("speech_seconds"),
            "segments": len(state.get("transcription_segments") or []),
            "transcript_excerpt": transcript[:700] + ("..." if len(transcript) > 700 else ""),
        },
        "linguistic": {
            "summary": linguistic.get("summary", ""),
            "lexical_register": (linguistic.get("vocabulary_analysis") or {}).get("lexical_register"),
            "sentence_complexity": (linguistic.get("grammar_analysis") or {}).get("sentence_complexity"),
            "features": linguistic_features,
            "accent_clues": accent_clues,
            "variety_signals": linguistic.get("variety_signals") or {},
        },
        "classification": {
            "predicted_accent": accent.get("predicted_accent"),
            "predicted_display": accent_display_name(accent.get("predicted_accent")),
            "confidence": accent.get("confidence"),
            "confidence_level": accent.get("confidence_level"),
            "model_score": accent.get("model_score"),
            "probability_margin": accent.get("probability_margin"),
            "audio_predicted_display": accent_display_name(accent.get("audio_predicted_accent")),
            "linguistic_changed_ranking": accent.get("linguistic_changed_ranking", False),
            "top_predictions": [
                {
                    "accent": accent_display_name(p.get("accent")),
                    "audio_probability": p.get("probability"),
                    "linguistic_support": p.get("linguistic_support"),
                    "combined": p.get("combined_score"),
                    "cosine": p.get("score"),
                }
                for p in accent.get("top_predictions", []) or []
            ],
            "segment_analysis": accent.get("segment_analysis") or {},
        },
        "validation": {
            "approved": bool(validation.get("approved")),
            "evidence_strength": validation.get("evidence_strength"),
            "confidence_adjustment": validation.get("confidence_adjustment"),
            "original_confidence": validation.get("original_confidence"),
            "refined_confidence": validation.get("refined_confidence"),
            "checks": validation.get("checks") or [],
            "supporting_evidence": validation.get("supporting_evidence") or [],
            "conflicting_evidence": validation.get("conflicting_evidence") or [],
            "alternatives": [
                {
                    "accent": a.get("display_name") or accent_display_name(a.get("accent")),
                    "rationale": a.get("rationale", ""),
                }
                for a in validation.get("alternative_hypotheses") or []
            ],
            "reasoning": validation.get("reasoning", ""),
        },
        "limitations": list(
            dict.fromkeys(
                (accent.get("limitations") or [])
                + (linguistic.get("limitations") or [])[:2]
            )
        ),
    }


def facts_for_llm(data: Dict[str, Any]) -> Dict[str, Any]:
    """Compact version of report_data for the LLM prompt."""

    c, v, l, s = data["classification"], data["validation"], data["linguistic"], data["speech"]
    return {
        "video_title": data["video"]["title"],
        "transcript_excerpt": s["transcript_excerpt"][:600],
        "speech": f"{s['word_count']} words, language {s['language']}, "
        f"{s['speech_seconds']}s of speech",
        "linguistic": {
            "summary": l["summary"],
            "lexical_register": l["lexical_register"],
            "sentence_complexity": l["sentence_complexity"],
            "notable_features": [
                f"{f['category']}: {f['feature']} (\"{f['evidence']}\")" for f in l["features"][:8]
            ],
            "regional_clues": [
                f"{x['clue']} -> {x['variety']} ({x['strength']})" for x in l["accent_clues"][:6]
            ],
        },
        "classification": {
            "predicted_accent": c["predicted_display"],
            "confidence": _pct(c["confidence"]),
            "confidence_level": c["confidence_level"],
            "alternatives": [
                f"{p['accent']} {_pct(p['combined'])}" for p in c["top_predictions"][1:4]
            ],
            "segment_votes": {
                accent_display_name(k): n
                for k, n in (c["segment_analysis"].get("votes") or {}).items()
            },
        },
        "validation": {
            "outcome": "approved" if v["approved"] else "not approved",
            "evidence_strength": v["evidence_strength"],
            "confidence": f"{_pct(v['original_confidence'])} -> {_pct(v['refined_confidence'])}",
            "supporting_evidence": v["supporting_evidence"][:4],
            "conflicting_evidence": v["conflicting_evidence"][:4],
            "alternatives": [a["accent"] for a in v["alternatives"]],
        },
    }


# =============================================================================
# Narrative
# =============================================================================

def template_narrative(data: Dict[str, Any]) -> Dict[str, Any]:
    c, v, l = data["classification"], data["validation"], data["linguistic"]
    outcome = "approved" if v["approved"] else "not approved"
    alternatives = ", ".join(a["accent"] for a in v["alternatives"]) or "none"
    return {
        "video_summary": f"The media titled \"{data['video']['title']}\" was analysed.",
        "linguistic_summary": l["summary"] or "No linguistic summary is available.",
        "classification_summary": (
            f"The acoustic model predicted a {c['predicted_display']} accent with "
            f"{_pct(c['confidence'])} confidence ({c['confidence_level']})."
        ),
        "validation_summary": (
            f"The prediction was {outcome} with {v['evidence_strength']} evidence. "
            f"Confidence was refined from {_pct(v['original_confidence'])} to "
            f"{_pct(v['refined_confidence'])}."
        ),
        "conclusion": (
            f"The most likely accent is {c['predicted_display']} ({outcome}). "
            f"Alternatives considered: {alternatives}."
        ),
        "key_findings": [],
    }


def deterministic_key_findings(data: Dict[str, Any]) -> List[str]:
    """Key findings built from the numbers, so they are always correct."""

    c, v, l, s = data["classification"], data["validation"], data["linguistic"], data["speech"]
    findings = [
        f"Predicted accent: {c['predicted_display']} with {_pct(v['refined_confidence'])} refined "
        f"confidence ({'approved' if v['approved'] else 'not approved'}, "
        f"{v['evidence_strength']} evidence).",
    ]
    if len(c["top_predictions"]) > 1:
        runner = c["top_predictions"][1]
        findings.append(
            f"Closest alternative: {runner['accent']} at {_pct(runner['combined'])} "
            f"(margin {_pct(c['probability_margin'])})."
        )
    seg = c["segment_analysis"]
    if seg.get("performed"):
        findings.append(
            f"{_pct(seg.get('agreement'))} of {seg.get('segments_analysed')} speech segments "
            "agree with the overall prediction."
        )
    if l["variety_signals"]:
        variety, score = next(iter(l["variety_signals"].items()))
        examples = [x["evidence"] for x in l["accent_clues"] if x["variety"] == variety][:2]
        example_text = f" (e.g. \"{examples[0]}\")" if examples else ""
        findings.append(f"Transcript clues point most to {variety}{example_text}.")
    else:
        findings.append("No variety-specific vocabulary or grammar was found in the transcript.")
    findings.append(f"{s['word_count']} words and {s['speech_seconds']} s of speech were analysed.")
    return findings[:5]


def generate_narrative(data: Dict[str, Any]) -> Dict[str, Any]:
    try:
        narrative = invoke_structured(
            system_prompt=PROMPT_PATH.read_text(encoding="utf-8").strip(),
            user_prompt="FACTS\n" + json.dumps(facts_for_llm(data), indent=2, ensure_ascii=False),
            schema=ReportNarrative,
            agent_name="Agent 6 (reporting)",
        )
        result = narrative.model_dump()
        # Numbers in bullet points must be exact: use computed findings.
        result["key_findings"] = deterministic_key_findings(data)
        result["source"] = "llm"
        return result
    except Exception as exc:
        logger.warning("Agent 6 narrative failed, using template: %s", exc)
        result = template_narrative(data)
        result["key_findings"] = deterministic_key_findings(data)
        result["source"] = f"template (LLM failed: {exc})"
        return result


# =============================================================================
# Markdown
# =============================================================================

def _md_cell(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "/").replace("\n", " ")


def render_markdown(data: Dict[str, Any]) -> str:
    n, c, v, l, s = (
        data["narrative"], data["classification"], data["validation"],
        data["linguistic"], data["speech"],
    )
    outcome = "✅ Approved" if v["approved"] else "⚠️ Not approved"
    lines: List[str] = [
        "# Accent Analysis Report",
        "",
        f"**Video:** {data['video']['title']}  ",
        f"**Uploader:** {data['video']['uploader']} · **Duration:** {data['video']['duration']}  ",
        f"**Generated:** {data['generated_at']} · **Run ID:** {data['run_id']}",
        "",
        "| Predicted accent | Confidence | Validation | Evidence strength |",
        "|---|---|---|---|",
        f"| **{c['predicted_display']}** | {_pct(v['refined_confidence'] if v['refined_confidence'] is not None else c['confidence'])} "
        f"({c['confidence_level']}) | {outcome} | {str(v['evidence_strength'] or 'N/A').title()} |",
        "",
    ]

    if n.get("key_findings"):
        lines += ["## Key Findings", ""] + [f"- {k}" for k in n["key_findings"]] + [""]

    lines += ["## Video Summary", "", n["video_summary"], ""]

    lines += [
        "## Speech Analysis Summary",
        "",
        f"- **Language:** {s['language']}"
        + (f" (probability {_pct(s['language_probability'])})" if s.get("language_probability") else ""),
        f"- **Transcript:** {s['word_count']} words in {s['segments']} segments",
        f"- **Speech analysed:** {s['speech_seconds']} s",
        "",
        f"> {s['transcript_excerpt']}",
        "",
    ]

    lines += [
        "## Linguistic Analysis Summary",
        "",
        n["linguistic_summary"],
        "",
        f"- **Lexical register:** {l['lexical_register']} · **Sentence complexity:** {l['sentence_complexity']}",
        "",
    ]
    if l["features"]:
        lines += ["| Category | Feature | Evidence |", "|---|---|---|"]
        lines += [
            f"| {_md_cell(f['category'])} | {_md_cell(f['feature'])} | \"{_md_cell(f['evidence'])}\" |"
            for f in l["features"]
        ]
        lines.append("")
    if l["accent_clues"]:
        lines += ["**Accent-related clues in the transcript**", "",
                  "| Clue | Evidence | Associated variety | Strength |", "|---|---|---|---|"]
        lines += [
            f"| {_md_cell(x['clue'])} | \"{_md_cell(x['evidence'])}\" | {_md_cell(x['variety'])} | {x['strength']} |"
            for x in l["accent_clues"]
        ]
        lines.append("")

    lines += ["## Accent Classification Summary", "", n["classification_summary"], ""]
    if c["top_predictions"]:
        lines += ["| Rank | Accent | Audio model | Linguistic support | Combined |", "|---|---|---|---|---|"]
        lines += [
            f"| {i} | {p['accent']} | {_pct(p['audio_probability'])} | {_pct(p['linguistic_support'])} | **{_pct(p['combined'])}** |"
            for i, p in enumerate(c["top_predictions"], 1)
        ]
        lines.append("")
    seg = c["segment_analysis"]
    if seg.get("performed"):
        votes = ", ".join(f"{accent_display_name(k)}: {n_}" for k, n_ in seg.get("votes", {}).items())
        lines += [
            f"- **Segment consistency:** {_pct(seg.get('agreement'))} of "
            f"{seg.get('segments_analysed')} speech segments agree ({votes})",
            "",
        ]
    if c.get("linguistic_changed_ranking"):
        lines += [f"- The audio model alone ranked **{c['audio_predicted_display']}** first; transcript clues changed the final ranking.", ""]

    lines += ["## Validation Summary", "", n["validation_summary"], ""]
    lines += [
        f"- **Outcome:** {outcome}",
        f"- **Evidence strength:** {v['evidence_strength']}",
        f"- **Confidence:** {_pct(v['original_confidence'])} → {_pct(v['refined_confidence'])} ({v['confidence_adjustment']})",
        "",
    ]
    if v["checks"]:
        icon = {"pass": "✅", "warning": "⚠️", "fail": "❌", "not_available": "➖"}
        lines += ["| Check | Result | Detail |", "|---|---|---|"]
        lines += [
            f"| {ch['name']} | {icon.get(ch['result'], '')} {ch['result']} | {_md_cell(ch['detail'])} |"
            for ch in v["checks"]
        ]
        lines.append("")
    if v["alternatives"]:
        lines += ["**Alternative hypotheses**", ""]
        lines += [f"- **{a['accent']}:** {a['rationale']}" for a in v["alternatives"]]
        lines.append("")
    if v["reasoning"]:
        lines += ["**Reviewer reasoning:** " + v["reasoning"], ""]

    lines += [
        "## Final Result",
        "",
        f"- **Predicted accent:** {c['predicted_display']}",
        f"- **Validation outcome:** {outcome}",
        f"- **Evidence strength:** {str(v['evidence_strength'] or 'N/A').title()}",
        f"- **Refined confidence:** {_pct(v['refined_confidence'])}",
        "",
        f"**Conclusion:** {n['conclusion']}",
        "",
    ]

    if data["limitations"]:
        lines += ["## Limitations", ""] + [f"- {x}" for x in data["limitations"]] + [""]

    return "\n".join(lines)


def generate_report(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return (report_data with narrative, markdown)."""

    data = build_report_data(state)
    data["narrative"] = generate_narrative(data)
    data["markdown"] = render_markdown(data)
    return data

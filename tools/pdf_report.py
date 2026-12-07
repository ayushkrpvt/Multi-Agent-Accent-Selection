"""
PDF export built directly from Agent 6's structured `report_data`
(not by converting Markdown line by line).

Layout:
  * header band with title and video details
  * result summary cards (accent, confidence, validation, evidence)
  * key findings
  * sections with narrative text and tables
    (accent ranking with bars, validation checks, linguistic clues)
  * limitations, footer with page numbers on every page
"""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PRIMARY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#2F6FB2")
LIGHT = colors.HexColor("#EEF3F9")
BORDER = colors.HexColor("#C9D6E6")
TEXT = colors.HexColor("#1E1E1E")
MUTED = colors.HexColor("#5F6B7A")
GOOD = colors.HexColor("#1E7B4F")
WARN = colors.HexColor("#B26A00")
BAD = colors.HexColor("#B3261E")

PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=20, textColor=colors.white, alignment=0, spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=9.5,
                                   textColor=colors.HexColor("#DCE6F2"), leading=13),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, textColor=PRIMARY, spaceBefore=12, spaceAfter=6),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontSize=9.8, leading=14,
                               textColor=TEXT, spaceAfter=4),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontSize=8.3, leading=11,
                                textColor=TEXT),
        "muted": ParagraphStyle("muted", parent=base["BodyText"], fontSize=8.5, leading=11,
                                textColor=MUTED),
        "bullet": ParagraphStyle("bullet", parent=base["BodyText"], fontSize=9.8, leading=14,
                                 leftIndent=10, bulletIndent=0, textColor=TEXT),
        "card_label": ParagraphStyle("card_label", parent=base["Normal"], fontSize=8,
                                     textColor=MUTED, alignment=TA_CENTER),
        "card_value": ParagraphStyle("card_value", parent=base["Normal"], fontName="Helvetica-Bold",
                                     fontSize=13, leading=16, textColor=PRIMARY, alignment=TA_CENTER),
        "th": ParagraphStyle("th", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.5,
                             textColor=colors.white),
        "quote": ParagraphStyle("quote", parent=base["BodyText"], fontName="Helvetica-Oblique",
                                fontSize=9, leading=13, textColor=MUTED, leftIndent=8),
    }


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text if text is not None else "")), style)


def _pct(value: Any) -> str:
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "N/A"


def _table(rows: List[List[Any]], widths: List[float], st: Dict[str, ParagraphStyle]) -> Table:
    header = [_p(h, st["th"]) for h in rows[0]]
    body = [
        [cell if not isinstance(cell, (str, int, float)) else _p(cell, st["small"]) for cell in row]
        for row in rows[1:]
    ]
    table = Table([header] + body, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def _bar(value: Any, width: float = 32 * mm) -> Table:
    """Small horizontal bar for a 0-1 value."""

    try:
        frac = max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        frac = 0.0
    filled = max(0.5, width * frac)
    cells = [["", ""]] if frac < 1 else [[""]]
    widths = [filled, width - filled] if frac < 1 else [width]
    bar = Table(cells, colWidths=widths, rowHeights=[3.2 * mm])
    style = [("BACKGROUND", (0, 0), (0, 0), ACCENT), ("LEFTPADDING", (0, 0), (-1, -1), 0),
             ("RIGHTPADDING", (0, 0), (-1, -1), 0)]
    if frac < 1:
        style.append(("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#DDE5EF")))
    bar.setStyle(TableStyle(style))
    return bar


def _header_band(data: Dict[str, Any], st: Dict[str, ParagraphStyle]) -> Table:
    video = data.get("video", {})
    subtitle = (
        f"<b>Video:</b> {escape(str(video.get('title')))}<br/>"
        f"<b>Uploader:</b> {escape(str(video.get('uploader')))} &nbsp;·&nbsp; "
        f"<b>Duration:</b> {escape(str(video.get('duration')))}<br/>"
        f"<b>Source:</b> {escape(str(video.get('url') or ''))}<br/>"
        f"<b>Generated:</b> {escape(str(data.get('generated_at')))} &nbsp;·&nbsp; "
        f"<b>Run ID:</b> {escape(str(data.get('run_id')))}"
    )
    band = Table(
        [[Paragraph("Accent Analysis Report", st["title"])], [Paragraph(subtitle, st["subtitle"])]],
        colWidths=[CONTENT_W],
    )
    band.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PRIMARY),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
    ]))
    return band


def _summary_cards(data: Dict[str, Any], st: Dict[str, ParagraphStyle]) -> Table:
    c, v = data.get("classification", {}), data.get("validation", {})
    approved = v.get("approved")
    refined = v.get("refined_confidence")
    strength = str(v.get("evidence_strength") or "N/A").title()
    cards = [
        ("PREDICTED ACCENT", c.get("predicted_display", "N/A"), PRIMARY),
        ("REFINED CONFIDENCE", f"{_pct(refined if refined is not None else c.get('confidence'))}"
                               f" ({c.get('confidence_level', '')})", PRIMARY),
        ("VALIDATION", "Approved" if approved else "Not approved", GOOD if approved else BAD),
        ("EVIDENCE STRENGTH", strength,
         {"Strong": GOOD, "Moderate": WARN, "Weak": BAD}.get(strength, PRIMARY)),
    ]
    row_label = [Paragraph(label, st["card_label"]) for label, _, _ in cards]
    row_value = [
        Paragraph(escape(str(value)), ParagraphStyle("cv", parent=st["card_value"], textColor=color))
        for _, value, color in cards
    ]
    table = Table([row_value, row_label], colWidths=[CONTENT_W / 4] * 4)
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER),
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("LINEBELOW", (0, 0), (-1, 0), 0, LIGHT),
        ("TOPPADDING", (0, 0), (-1, 0), 9),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return table


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.line(MARGIN, 13 * mm, PAGE_W - MARGIN, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        MARGIN, 9 * mm,
        "Multi-Agent Accent Analysis System · Automated analysis; confidence values are model-derived, not calibrated.",
    )
    canvas.drawRightString(PAGE_W - MARGIN, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def create_pdf_report(data: Dict[str, Any]) -> BytesIO:
    """Render Agent 6's report_data to a PDF and return it as BytesIO."""

    st = _styles()
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=20 * mm,
        title="Accent Analysis Report", author="Multi-Agent Accent Analysis System",
    )

    n = data.get("narrative", {})
    c = data.get("classification", {})
    v = data.get("validation", {})
    l = data.get("linguistic", {})
    s = data.get("speech", {})

    story: List[Any] = [_header_band(data, st), Spacer(1, 10), _summary_cards(data, st), Spacer(1, 6)]

    if n.get("key_findings"):
        story.append(_p("Key Findings", st["h2"]))
        story += [Paragraph(escape(k), st["bullet"], bulletText="•") for k in n["key_findings"]]

    # Video & speech
    story.append(_p("Video Summary", st["h2"]))
    story.append(_p(n.get("video_summary", ""), st["body"]))

    story.append(_p("Speech Analysis Summary", st["h2"]))
    story.append(_table(
        [["Language", "Words", "Transcript segments", "Speech analysed"],
         [s.get("language"), s.get("word_count"), s.get("segments"),
          f"{s.get('speech_seconds')} s"]],
        [CONTENT_W / 4] * 4, st,
    ))
    if s.get("transcript_excerpt"):
        story += [Spacer(1, 6), _p("Transcript excerpt", st["muted"]),
                  _p(f"“{s['transcript_excerpt']}”", st["quote"])]

    # Linguistic
    story.append(_p("Linguistic Analysis Summary", st["h2"]))
    story.append(_p(n.get("linguistic_summary", ""), st["body"]))
    story.append(_p(
        f"Lexical register: {l.get('lexical_register')}   ·   "
        f"Sentence complexity: {l.get('sentence_complexity')}", st["muted"]))
    if l.get("features"):
        story.append(Spacer(1, 5))
        story.append(_table(
            [["Category", "Feature", "Evidence"]]
            + [[f["category"], f["feature"], f"“{f['evidence']}”"] for f in l["features"]],
            [28 * mm, 60 * mm, CONTENT_W - 88 * mm], st,
        ))
    if l.get("accent_clues"):
        story.append(Spacer(1, 6))
        story.append(_p("Accent-related clues in the transcript", st["muted"]))
        story.append(_table(
            [["Clue", "Evidence", "Variety", "Strength"]]
            + [[x["clue"], f"“{x['evidence']}”", x["variety"], x["strength"]] for x in l["accent_clues"]],
            [48 * mm, CONTENT_W - 118 * mm, 45 * mm, 25 * mm], st,
        ))

    # Classification
    ranking = [["#", "Accent", "Audio model", "Linguistic", "Combined", ""]]
    for i, p in enumerate(c.get("top_predictions", []), 1):
        ranking.append([str(i), p["accent"], _pct(p.get("audio_probability")),
                        _pct(p.get("linguistic_support")), _pct(p.get("combined")),
                        _bar(p.get("combined"))])
    block = [_p("Accent Classification Summary", st["h2"]),
             _p(n.get("classification_summary", ""), st["body"])]
    if len(ranking) > 1:
        block.append(_table(ranking, [8 * mm, 45 * mm, 24 * mm, 22 * mm, 22 * mm,
                                      CONTENT_W - 121 * mm], st))
    seg = c.get("segment_analysis") or {}
    if seg.get("performed"):
        votes = ", ".join(f"{k}: {n_}" for k, n_ in (seg.get("votes") or {}).items())
        block.append(Spacer(1, 4))
        block.append(_p(
            f"Segment consistency: {_pct(seg.get('agreement'))} of {seg.get('segments_analysed')} "
            f"speech segments agree ({votes}).", st["muted"]))
    story.append(KeepTogether(block))

    # Validation
    story.append(_p("Validation Summary", st["h2"]))
    story.append(_p(n.get("validation_summary", ""), st["body"]))
    result_colors = {"pass": GOOD, "warning": WARN, "fail": BAD, "not_available": MUTED}
    checks = [["Check", "Result", "Detail"]]
    for ch in v.get("checks", []):
        colour = result_colors.get(ch.get("result"), TEXT)
        checks.append([
            ch.get("name"),
            Paragraph(f"<font color='{colour.hexval()}'><b>{escape(str(ch.get('result', '')).replace('_', ' ').upper())}</b></font>", st["small"]),
            ch.get("detail"),
        ])
    if len(checks) > 1:
        story.append(_table(checks, [40 * mm, 24 * mm, CONTENT_W - 64 * mm], st))
    story.append(Spacer(1, 4))
    story.append(_p(
        f"Confidence: {_pct(v.get('original_confidence'))} → {_pct(v.get('refined_confidence'))} "
        f"({v.get('confidence_adjustment')})", st["muted"]))
    if v.get("alternatives"):
        story.append(Spacer(1, 4))
        story.append(_table(
            [["Alternative hypothesis", "Rationale"]]
            + [[a["accent"], a["rationale"]] for a in v["alternatives"]],
            [45 * mm, CONTENT_W - 45 * mm], st,
        ))
    if v.get("reasoning"):
        story += [Spacer(1, 6), _p("Reviewer reasoning", st["muted"]), _p(v["reasoning"], st["body"])]

    # Final result
    approved = v.get("approved")
    final = Table(
        [[Paragraph(
            f"<b>Final result:</b> {escape(str(c.get('predicted_display')))} &nbsp;·&nbsp; "
            f"{'Approved' if approved else 'Not approved'} &nbsp;·&nbsp; "
            f"{escape(str(v.get('evidence_strength') or 'N/A').title())} evidence &nbsp;·&nbsp; "
            f"{_pct(v.get('refined_confidence'))} confidence<br/><br/>"
            f"{escape(str(n.get('conclusion', '')))}",
            st["body"])]],
        colWidths=[CONTENT_W],
    )
    final.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("LINEBEFORE", (0, 0), (0, -1), 3, GOOD if approved else WARN),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [_p("Final Result", st["h2"]), final]

    if data.get("limitations"):
        story.append(_p("Limitations", st["h2"]))
        story += [Paragraph(escape(x), st["bullet"], bulletText="•") for x in data["limitations"]]

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    buffer.seek(0)
    return buffer

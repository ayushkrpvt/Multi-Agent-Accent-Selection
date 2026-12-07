from __future__ import annotations

import json
from io import BytesIO
from xml.sax.saxutils import escape
import pandas as pd
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from graph.workflow import (
    run_workflow,
)


st.set_page_config(
    page_title="Accent Analysis System",
    page_icon="🎙️",
    layout="wide",
)


def create_pdf_report(
    report_text: str,
    predicted_accent: str,
    validation_status: str,
    evidence_strength: str,
) -> BytesIO:
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
    )

    styles = getSampleStyleSheet()
    story = [
        Paragraph(
            "MULTI-AGENT ACCENT ANALYSIS REPORT",
            styles["Title"],
        ),
        Spacer(1, 12),
        Paragraph(
            (
                f"<b>Predicted Accent:</b> {escape(predicted_accent)}<br/>"
                f"<b>Validation:</b> {escape(validation_status)}<br/>"
                f"<b>Evidence Strength:</b> {escape(evidence_strength)}"
            ),
            styles["BodyText"],
        ),
        Spacer(1, 20),
    ]

    for line in report_text.split("\n"):
        line = line.strip()

        if not line:
            story.append(
                Spacer(1, 4)
            )
            continue

        story.append(
            Paragraph(
                escape(line),
                styles["BodyText"],
            )
        )

    doc.build(story)
    buffer.seek(0)
    return buffer


st.title(
    "🎙️ Multi-Agent Accent Analysis System"
)

st.markdown(
    """
Analyze a public video URL using:

- Agent 1: Video Processing
- Agent 2: Speech-To-Text
- Agent 3: Linguistic Analysis (Gemini)
- Agent 4: Accent Classification (SpeechBrain)
- Agent 5: Validation (Gemini)
- Agent 6: Reporting (Ollama)
"""
)

video_url = st.text_input(
    "Public Video URL",
    placeholder="https://www.youtube.com/watch?v=...",
)

run_button = st.button(
    "Run Accent Analysis",
    type="primary",
)

if "workflow_state" not in st.session_state:
    st.session_state.workflow_state = None

state = st.session_state.workflow_state

if run_button or state:

    if run_button:

        if not video_url.strip():

            st.error(
                "Please enter a valid URL."
            )

            st.stop()

        with st.spinner(
            "Running multi-agent workflow..."
        ):

            st.session_state.workflow_state = run_workflow(
                video_url=video_url,
            )

    state = st.session_state.workflow_state

    if not state:
        st.stop()

    workflow_status = state.get(
        "workflow_status"
    )

    if workflow_status == "failed":

        st.error(
            state.get(
                "workflow_error",
                "Workflow failed.",
            )
        )

    else:

        st.success(
            "Workflow completed successfully."
        )

    report_tab, trace_tab, raw_tab = st.tabs(
        [
            "📄 Final Report",
            "🔍 Agent Trace",
            "🧩 Raw Outputs",
        ]
    )

    # =====================================================
    # Report Tab
    # =====================================================

    with report_tab:

        st.subheader(
            "Analysis Summary"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Predicted Accent",
                str(
                    state.get(
                        "predicted_accent",
                        "N/A",
                    )
                    or "N/A"
                ).title(),
            )

        with col2:

            validation = state.get(
                "final_result_approved"
            )

            st.metric(
                "Validation",
                (
                    "✅ Approved"
                    if validation
                    else "❌ Rejected"
                ),
            )

        with col3:

            st.metric(
                "Evidence Strength",
                str(
                    state.get(
                        "evidence_strength",
                        "N/A",
                    )
                    or "N/A"
                ).title(),
            )

        st.divider()

        st.subheader(
            "Accent Analysis Report"
        )

        original_report = str(
            state.get(
                "final_report",
                "",
            )
            or ""
        )
        report = str(original_report or "").replace(
            "# ACCENT ANALYSIS REPORT",
            "ACCENT ANALYSIS REPORT",
        ).replace(
            "## ",
            "#### ",
        )

        if report:
            st.markdown(report)

            pdf_buffer = create_pdf_report(
                report_text=original_report,
                predicted_accent=str(
                    state.get(
                        "predicted_accent",
                        "N/A",
                    )
                    or "N/A"
                ).title(),
                validation_status=(
                    "Approved"
                    if state.get(
                        "final_result_approved"
                    )
                    else "Rejected"
                ),
                evidence_strength=str(
                    state.get(
                        "evidence_strength",
                        "N/A",
                    )
                    or "N/A"
                ).title(),
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_buffer,
                file_name="accent_analysis_report.pdf",
                mime="application/pdf",
            )
        else:
            st.error("No report generated.")

        st.divider()

        st.subheader(
            "Alternative Accents"
        )

        alternatives = state.get(
            "alternative_accents",
            [],
        )

        if alternatives:
            alternatives_df = pd.DataFrame(
                alternatives
            ).rename(
                columns={
                    "accent": "Accent",
                    "score": "Score",
                }
            )
            st.dataframe(
                alternatives_df,
                width="stretch",
            )

        else:

            st.info(
                "No alternative accents."
            )

    # =====================================================
    # Trace Tab
    # =====================================================

    with trace_tab:

        st.subheader(
            "Workflow Execution Trace"
        )

        trace = state.get(
            "trace",
            [],
        )

        if not trace:

            st.warning(
                "No trace available."
            )

        else:

            for step in trace:

                status = step.get(
                    "status",
                    "",
                )

                agent = step.get(
                    "agent",
                    "",
                )

                timestamp = step.get(
                    "timestamp",
                    "",
                )

                message = step.get(
                    "message",
                    "",
                )

                if status in (
                    "completed",
                    "success",
                ):
                    st.success(
                        f"{agent}\n\n{message}"
                    )

                elif status in (
                    "failed",
                    "error",
                ):
                    st.error(
                        f"{agent}\n\n{message}"
                    )

                elif status == "running":
                    st.info(
                        f"{agent}\n\n{message}"
                    )

                else:
                    st.write(
                        f"{agent}: {message}"
                    )

                st.caption(
                    timestamp
                )

    # =====================================================
    # Raw Outputs Tab
    # =====================================================

    with raw_tab:

        st.subheader(
            "Agent Outputs"
        )

        with st.expander(
            "Agent 1 - Video Processing",
            expanded=False,
        ):
            st.json(
                state.get(
                    "video_processing",
                    {},
                )
            )

        with st.expander(
            "Agent 2 - Speech To Text",
            expanded=False,
        ):
            st.json(
                {
                    "language":
                    state.get(
                        "detected_language"
                    ),
                    "transcript":
                    state.get(
                        "transcript"
                    ),
                }
            )

        with st.expander(
            "Agent 3 - Linguistic Analysis",
            expanded=False,
        ):
            st.json(
                state.get(
                    "linguistic_analysis",
                    {},
                )
            )

        with st.expander(
            "Agent 4 - Accent Classification",
            expanded=False,
        ):
            st.json(
                state.get(
                    "accent_classification",
                    {},
                )
            )

        with st.expander(
            "Agent 5 - Validation",
            expanded=False,
        ):
            st.json(
                state.get(
                    "validation_result",
                    {},
                )
            )

        with st.expander(
            "Complete Workflow State",
            expanded=False,
        ):
            st.code(
                json.dumps(
                    state,
                    indent=2,
                    default=str,
                ),
                language="json",
            )

with st.expander(
    "Full Workflow State",
    expanded=True,
):
    st.json(state)
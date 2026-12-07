multi-agent-accent-detection/
│
├── app.py
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── graph/
│   ├── __init__.py
│   ├── state.py
│   ├── workflow.py
│   └── routing.py
│
├── agents/
│   ├── __init__.py
│   ├── video_processing_agent.py
│   ├── speech_to_text_agent.py
│   ├── linguistic_analysis_agent.py
│   ├── accent_classification_agent.py
│   ├── validation_agent.py
│   └── reporting_agent.py
│
├── tools/
│   ├── __init__.py
│   ├── url_validator.py
│   ├── video_downloader.py
│   ├── audio_converter.py
│   ├── transcription_tool.py
│   ├── audio_segmentation_tool.py
│   ├── acoustic_feature_tool.py
│   ├── accent_classifier_tool.py
│   └── confidence_tool.py
│
├── schemas/
│   ├── __init__.py
│   ├── video_schema.py
│   ├── transcript_schema.py
│   ├── linguistic_schema.py
│   ├── classification_schema.py
│   ├── validation_schema.py
│   └── report_schema.py
│
├── config/
│   ├── settings.py
│   ├── regional_terms.json
│   └── accent_labels.json
│
├── prompts/
│   ├── linguistic_analysis_prompt.txt
│   ├── validation_prompt.txt
│   └── reporting_prompt.txt
│
├── data/
│   ├── downloads/
│   ├── audio/
│   ├── transcripts/
│   └── reports/
│
├── models/
│   └── .gitkeep
│
├── logs/
│   └── .gitkeep
│
├── evaluation/
│   ├── evaluation_manifest.csv
│   ├── evaluate_classifier.py
│   └── evaluation_results/
│
└── tests/
    ├── __init__.py
    ├── test_url_validator.py
    ├── test_video_processing.py
    ├── test_transcription.py
    ├── test_accent_classifier.py
    ├── test_confidence.py
    └── test_workflow.py

## Running the implemented workflow

The LangGraph workflow currently runs the video-processing, speech-to-text,
and linguistic-analysis agents in sequence. If video processing fails, the
downstream stages are marked as skipped. Accent classification and validation
are not implemented in the graph yet.

Run it from the project root:

```python
from graph.workflow import run_workflow

result = run_workflow("https://www.youtube.com/watch?v=VIDEO_ID")
print(result["workflow_status"])
print(result.get("linguistic_analysis"))
```

The workflow state is defined by `graph/state.py`, and `graph/workflow.py`
builds and exposes the compiled graph.
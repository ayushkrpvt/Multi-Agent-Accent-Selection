# Multi-Agent Accent Analysis System

Paste a public YouTube URL. Six agents orchestrated with **LangGraph** download the audio, transcribe it, analyse the language, classify the accent, validate the result and write an explainable report (Markdown + PDF). Everything runs **locally**: Faster-Whisper, SpeechBrain and Ollama.

```
START → 1 Video Processing → 2 Speech-to-Text → 3 Linguistic Analysis
      → 4 Accent Classification → 5 Validation → 6 Reporting → END
```

| # | Agent | What it does | Technology |
|---|---|---|---|
| 1 | Video Processing | Validates the URL, downloads media, extracts 16 kHz mono WAV | yt-dlp, FFmpeg |
| 2 | Speech-to-Text | Local transcription with VAD, transcript validation | Faster-Whisper small |
| 3 | Linguistic Analysis | Vocabulary, grammar, regional phrases, idioms, discourse markers, **accent indicators** + deterministic regional-lexicon scan | Ollama (structured output) |
| 4 | Accent Classification | Classifies the **speech parts** of the audio, **confidence scores**, segment-by-segment consistency, combines audio (80%) with linguistic clues (20%) | SpeechBrain ECAPA (CommonAccent) |
| 5 | Validation (critic) | 6–7 evidence checks in Python, **refined confidence**, conflicting evidence, alternative hypotheses; Ollama reviews as a critic | Python rules + Ollama |
| 6 | Reporting | Facts and tables from the data, narrative from the LLM, Markdown + PDF | Ollama + ReportLab |

## Setup (Windows / macOS)

1. **Python 3.10–3.12**, then:
   ```bash
   python -m venv venv
   venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Ollama**: install from https://ollama.com and pull a model:
   ```bash
   ollama pull llama3.2
   ```
3. **Local models** (not in git):
   - `models/whisper/faster-whisper-small/` (config.json, model.bin, tokenizer.json, vocabulary.txt)
   - `models/accent_ecapa/` (hyperparams.yaml, embedding_model.ckpt, classifier.ckpt, accent_encoder.txt) from `Jzuluaga/accent-id-commonaccent_ecapa`
4. **Config**: `copy .env.example .env` (macOS: `cp`) and check `OLLAMA_MODEL_NAME` matches `ollama list`.

## Run

```bash
streamlit run app.py
```

- **Live agent trace:** each agent's result and timing appear while the workflow runs.
- **Recent sessions (sidebar):** every analysis (link + report) is saved to `data/outputs/sessions/` and can be reopened after restarting the app.
- **Tabs:** Final Report (Markdown, PDF and Markdown download) · Agent Trace (timeline + detailed event log) · Raw Outputs (exactly what each of the 6 agents returned, downloadable as JSON).

From Python:

```python
from graph.workflow import run_workflow
state = run_workflow("https://www.youtube.com/watch?v=VIDEO_ID")
print(state["predicted_accent"], state["final_result_approved"])
print(state["final_report"])
```

## Accent evaluation (all 16 model accents)

`evaluation/README.md` lists **33 YouTube test clips covering all 16 accents** the SpeechBrain model can output, with the results. In short: England, US, Indian, Australian and Scottish are recognised reliably. Most other accents are labelled England or US, with the correct accent often in the top 3. This is a limitation of the model itself (SpeechBrain's own `classify_file` scores the same). Re-run with `python -m evaluation.evaluate_accents`.

## Tests

```bash
pytest
```

Offline tests (no Ollama, YouTube or models needed): Agent 3 repair and grounding, lexicon scan, Agent 4 probability and evidence combination, Agent 5 rules and critic behaviour, report and PDF generation, session store, graph structure.

## How reliability is achieved with a small local LLM

- **Context window 8192** (was 2048, which silently cut off the prompt instructions).
- **Ollama structured outputs:** each Pydantic schema is passed as `format=<JSON schema>`, so the model can only produce valid fields and values. Invalid replies are retried with the validation error.
- **Grounding:** every linguistic feature must quote the transcript (case/punctuation-insensitive); rules remove place-name "regional phrases", generic placeholder names and duplicates. Rejected items are listed in the raw output.
- **Numbers never come from the LLM:** confidence, margins, segment agreement, validation checks, alternative rationales and key findings are computed in Python.
- **Graceful degradation:** if Ollama fails, Agent 3 keeps the lexicon scan, Agent 5 uses rule-based reasoning and Agent 6 uses a template narrative, so a report is always produced.

## Key settings (`config/settings.py` / `.env`)

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL_NAME` | `llama3.2:latest` | Ollama model for Agents 3, 5, 6 |
| `OLLAMA_NUM_CTX` | 8192 | Context window (tokens) |
| `MAXIMUM_LINGUISTIC_LLM_WORDS` | 900 | Transcript words sent to the LLM |
| `ACCENT_SOFTMAX_SCALE` | 10 | Cosine → confidence conversion |
| `ACCENT_PRIOR_CORRECTION` | 0.0 | Optional bias correction for the model's US/England preference (try 0.5) |
| `OLLAMA_NUM_PREDICT` / `OLLAMA_REPEAT_PENALTY` | 1800 / 1.15 | Stop small models getting stuck repeating text |
| `AUDIO_EVIDENCE_WEIGHT` / `LINGUISTIC_EVIDENCE_WEIGHT` | 0.8 / 0.2 | Evidence combination in Agent 4 |
| `MINIMUM_ACCENT_CONFIDENCE` | 0.60 | Refined confidence needed for approval |
| `MINIMUM_ACCENT_SCORE_MARGIN` | 0.15 | Margin over the runner-up |
| `MINIMUM_SEGMENT_AGREEMENT` | 0.60 | Share of speech segments that must agree |

Confidence values are derived from the model's similarity scores. They are **not calibrated probabilities**.

## Project structure

```
app.py                     Streamlit UI (live trace, sessions, raw outputs, PDF)
graph/workflow.py          LangGraph workflow, stream_workflow(), run_workflow()
graph/state.py             Shared workflow state
agents/                    The six agents
tools/ollama_tools.py      Shared Ollama client + structured-output helper
tools/linguistic_analysis_tools.py   Agent 3 prompt, repair, grounding, lexicon
tools/accent_classification_tools.py Agent 4 model, speech extraction, segments
tools/validation_tools.py  Agent 5 checks, confidence refinement, LLM critic
tools/reporting_tools.py   Agent 6 report data, narrative, Markdown
tools/pdf_report.py        PDF export
tools/session_store.py     Recent sessions
prompts/                   Prompts for Agents 3, 5, 6
schemas/                   Pydantic schemas
tests/                     Offline tests
evaluation/                Accent test videos, evaluation script, results
```

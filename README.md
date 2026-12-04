# 🩺 AI Doctor: A Multi-Modal Medical Diagnostic System

**Describe your symptoms. Or speak them. Or show them.** AI Doctor accepts text,
voice and medical images, together in a single request, and returns one
structured, explainable clinical assessment.

[![CI](https://github.com/chaxhu/AI-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/chaxhu/AI-Doctor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-403%20offline-brightgreen.svg)](#testing)
[![Coverage](https://img.shields.io/badge/coverage-91%25-brightgreen.svg)](#testing)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style](https://img.shields.io/badge/lint-ruff-purple.svg)](https://docs.astral.sh/ruff/)

> ⚠️ **This is a triage-support and educational tool, not a medical device.**
> It does not diagnose. Every response carries a disclaimer, flags red-flag
> symptoms, and refers the user to a qualified clinician. Do not use it to make
> real clinical decisions.

---

## What it does

| Input | Handling |
|---|---|
| 🎤 **Voice** | Transcribed by Whisper (`whisper-large-v3` on Groq, or `openai-whisper` offline). |
| 📷 **Image** | Flattened to RGB, downscaled to ≤1280px, encoded as a JPEG data URL for the vision model. |
| 📝 **Text** | Passed through with the patient's own wording preserved. |

All three converge into **one** model turn, not three separate calls, so the
model can connect *"it's been itchy for three days"* (spoken) with *"my lower
back"* (typed) and the photo you uploaded.

The output is a validated `DiagnosisReport`, not free text:

```json
{
  "diagnosis": "Allergic contact dermatitis",
  "reasoning": "Localised itch and erythema appearing over three days...",
  "differential": [{"name": "Atopic eczema", "confidence": 0.35, "rationale": "..."}],
  "symptoms": ["Itching of the back", "Redness of the skin"],
  "possible_causes": ["A new detergent or soap"],
  "recommended_actions": ["Apply a fragrance-free emollient twice daily"],
  "red_flags": ["Spreading redness with fever"],
  "follow_up_questions": ["Any new medication in the last month?"],
  "urgency": "routine"
}
```

…which is then projected into Markdown for the UI, JSON for the API, and a short
spoken script for text-to-speech.

---

## Quick start

> New to Python? Follow the step-by-step guide in [`SETUP.md`](SETUP.md).

```bash
# 1. Install
git clone https://github.com/chaxhu/AI-Doctor.git && cd AI-Doctor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app]"

# 2. Configure: a free Groq key is the only requirement
cp .env.example .env
#   then set GROQ_API_KEY=gsk_...   (https://console.groq.com/keys)

# 3. Run
ai-doctor ui                 # → http://127.0.0.1:7860
```

That is the whole setup. No GPU, no model downloads, no database.

### Try it without the browser

```bash
ai-doctor diagnose --text "I have a sore throat, fever and red eyes"
ai-doctor diagnose --image rash.jpg --text "itchy for three days"
ai-doctor diagnose --audio note.mp3 --speak      # reads the answer aloud
ai-doctor diagnose --record --json               # record from the mic, print JSON
ai-doctor transcribe assets/samples/patient_query_01.mp3
ai-doctor serve                                  # REST API on :8000
```

A typical text-only request (RAG off, `openai/gpt-oss-120b` on Groq's free tier)
took a median of 2.1 s, ranging from 1.6 s to 4.1 s. Measured as wall-clock time
around `DiagnosticEngine().diagnose(text=...)` for five different symptom
descriptions, one after another, with 25 s between calls to stay under the
rate limit. Most of that time is the model call.

### Or in Python

```python
from ai_doctor.core.engine import DiagnosticEngine

report = DiagnosticEngine().diagnose(
    text="itchy back for three days",
    image="rash.jpg",
    audio="voice_note.mp3",
)
print(report.urgency)          # Urgency.ROUTINE
print(report.to_markdown())
```

---

## Interfaces

**Gradio web UI** (`ai-doctor ui`): four tabs: Text, Voice, Image, and Combined.
Every assessment can be read aloud, and the raw structured output is one click
away for inspection.

**REST API** (`ai-doctor serve`): `POST /diagnose` (multipart),
`POST /diagnose/json` (base64), `POST /speak`, `GET /health`. OpenAPI docs at
`/docs`. Full reference in [`docs/api.md`](docs/api.md).

**CLI** (`ai-doctor …`): everything above, plus microphone capture and
transcription, with proper exit codes for scripting.

---

## How it works

```
                  ┌───────────────────────────────┐
   voice note ───►│  Whisper  (hosted or local)   │──► transcript ─┐
                  └───────────────────────────────┘                │
   typed text ─────────────────────────────────────────────────────┤
                  ┌───────────────────────────────┐                │
   image ────────►│  RGB → ≤1280px → JPEG base64  │──► data URL ───┤
                  └───────────────────────────────┘                ▼
                                            ┌────────────────────────────────┐
                                            │ ONE user turn: [text, image]   │
                                            │ + chain-of-thought system      │
                                            │   prompt with a JSON contract  │
                                            └───────────────┬────────────────┘
                                                            ▼
                                            ┌────────────────────────────────┐
                                            │ Groq · qwen3.8-27b / gpt-oss  │
                                            └───────────────┬────────────────┘
                                                            ▼
                                            ┌────────────────────────────────┐
                                            │ Tolerant JSON recovery         │
                                            │ → DiagnosisReport (pydantic)   │
                                            └───────────────┬────────────────┘
                                                            ▼
                                       Markdown  ·  JSON  ·  spoken audio
```

Three engineering decisions carry most of the weight:

1. **One turn, not three.** Vision models attend over a single turn's content
   parts. Splitting the words from the picture costs the model the link between
   them, so `build_messages` packs both into one user message.
2. **A JSON contract, not prose.** Free text cannot be rendered consistently,
   spoken selectively, or tested. The prompt specifies a schema; pydantic
   enforces it; every surface is a projection of that one object.
3. **Forgiving parsing, strict types.** Models drift from any schema:
   `differential` comes back as strings *or* dicts keyed `condition`, `urgency`
   says "moderate", a list arrives as a bare string. The validators normalise all
   of it without inventing data. There is a fallback for models that reject JSON
   mode entirely.

Full write-up: [`docs/architecture.md`](docs/architecture.md).

---

## Retrieval (RAG)

Optionally, answers can be grounded in **MedlinePlus** health-topic summaries
(public domain, National Library of Medicine) and cite the passages they used.
It is **off by default**; with it off, the messages sent to the model are
byte-for-byte what they were before RAG existed (a golden-file test proves it).

**What happens when it is on.** The typed text and voice transcript are embedded
and used to find the 4 closest MedlinePlus passages. Those go into the prompt
inside a clearly delimited reference block, each with an id. The model is asked
to answer from them, list the ids it relied on in `cited_chunk_ids`, and say so
when they don't cover the question. The engine then checks every cited id
against the passages it actually sent: unknown ids are dropped and logged, and
only verified citations reach the user as `sources` (title + MedlinePlus link).
Image-only requests skip retrieval, since there is no text to search with.

```bash
pip install -e ".[rag]"
# Download the health-topics XML from https://medlineplus.gov/xml.html into data/rag/raw/
ai-doctor index build --corpus data/rag/raw/mplus_topics_2026-12-01.xml
ai-doctor index info                       # model, chunk settings, chunk count
RAG_ENABLED=true ai-doctor diagnose --text "sore throat and it hurts to swallow" --json
```

**Design choices.**
- **Corpus:** MedlinePlus summaries only, because they are public domain. The
  A.D.A.M. encyclopedia and drug monographs on the same site are copyrighted.
- **Embeddings:** `BAAI/bge-small-en-v1.5`, run locally (384 dimensions, MIT
  licence). Vectors are L2-normalised, so FAISS inner-product search
  (`IndexFlatIP`) is cosine similarity. Exact search is fine at 2,068 chunks.
- **Chunking:** 350 tokens with 50 overlap, split on headings, then paragraphs,
  then sentences. A MedlinePlus section usually fits in one chunk, which keeps
  retrieval precise and stays under bge-small's 512-token limit. The overlap
  keeps a sentence on a boundary whole in at least one chunk.
- **Citation validation:** the model's ids are never trusted. Anything not in
  the retrieved set is dropped before it reaches the API or the UI.

**Results** (from [`eval/RESULTS.md`](eval/RESULTS.md); 22 in-corpus and 4
out-of-corpus cases, `openai/gpt-oss-120b` at temperature 0 for both modes,
Wilson 95% intervals). **Scope:** the eval covers text-only requests, which use
`TEXT_MODEL`. Requests with an image use `DIAGNOSIS_MODEL` and skip retrieval,
so they were not evaluated.

| Metric | RAG off | RAG on |
|---|---|---|
| Retrieval hit@1 | n/a | 9/22 = 41% (95% CI 23%-61%) |
| Retrieval hit@3 | n/a | 17/22 = 77% (95% CI 57%-90%) |
| Retrieval hit@5 | n/a | 18/22 = 82% (95% CI 61%-93%) |
| Key-fact coverage | 30/44 = 68% (95% CI 53%-80%) | 31/44 = 70% (95% CI 56%-82%) |
| Urgency exact agreement | 14/22 = 64% (95% CI 43%-80%) | 14/22 = 64% (95% CI 43%-80%) |
| Under-triage (less urgent than expected) | 1/22 | 0/22 |
| Citation validity, before the validator | n/a | 38/38 = 100% (95% CI 91%-100%); 0 id(s) dropped |
| Answers citing the expected topic | n/a | 17/22 = 77% (95% CI 57%-90%) |

Out of corpus (RAG on): 1 pass, 0 partial, 1 fail, 2 that neither said "not
covered" nor cited anything; 1/4 still cited something.

**What this shows, honestly.** RAG did not make answers cover more facts or
triage better: the differences are within noise. What it adds is checkable
sources, and every citation the model made pointed to a passage it had been
given. It is weaker at admitting a gap: in 3 of 4 out-of-corpus cases the model
answered from general knowledge without saying the reference did not cover the
question. RAG on also produced one answer with no urgency at all (appendicitis),
which the under-triage count does not show. The manual review of all 26 answer
pairs is still pending ([`eval/review.md`](eval/review.md)).

**Limitations.** Small sample with wide intervals. Phrase-match scoring misses
paraphrases and favours corpus wording. Many key facts are general medical
knowledge, so coverage looks similar either way. Nothing here is clinically
validated. Retrieval is text-only.

**Future work.** Image-aware retrieval, a Docker image with the RAG extra, and a
retry when the model omits a required field such as urgency.

A plain-English tour of the whole flow is in
[`docs/rag_walkthrough.md`](docs/rag_walkthrough.md).

---

## Fine-tuning

The app runs on a hosted model, but the project's research objectives are
reproducible from `training/`:

| Objective | Base model | Dataset | Script |
|---|---|---|---|
| **1: Text CoT** | DeepSeek-R1-Distill-Llama-8B | [`medical-o1-reasoning-SFT`](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) (25.4k) | `finetune_text_cot.py` |
| **2a: Radiology** | Llama-3.2-11B-Vision-Instruct | [`Radiology_mini`](https://huggingface.co/datasets/unsloth/Radiology_mini) (ROCOv2) | `finetune_vision.py --domain radiology` |
| **2b: Dermatology** | Llama-3.2-11B-Vision-Instruct | [`Med-MAT`](https://huggingface.co/datasets/FreedomIntelligence/Med-MAT) | `finetune_vision.py --domain dermatology` |

All three use 4-bit QLoRA (rank 16) through TRL's `SFTTrainer`, accelerated by
unsloth where available. Needs a ≥16 GB NVIDIA GPU.

```bash
pip install -r requirements-train.txt
python training/finetune_text_cot.py --num-samples 100 --max-steps 5   # smoke test
python training/finetune_text_cot.py --config training/configs/text_cot.yaml
```

Details: [`docs/training.md`](docs/training.md) · [`docs/datasets.md`](docs/datasets.md)

---

## Configuration

Everything is set through `.env` (see [`.env.example`](.env.example)); nothing
outside `ai_doctor.config` reads the environment directly.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | n/a | **Required.** From [console.groq.com](https://console.groq.com/keys). |
| `DIAGNOSIS_MODEL` | `qwen/qwen3.8-27b` | Used when an image is present. |
| `TEXT_MODEL` | `openai/gpt-oss-120b` | Used for text-only requests. |
| `STT_BACKEND` | `groq` | `groq` (hosted) or `local` (offline `openai-whisper`). |
| `TTS_PROVIDER` | `gtts` | `gtts` (free) or `elevenlabs` (needs a key). |
| `MAX_IMAGE_PIXELS` | `1280` | Longest edge after downscaling. |
| `TEMPERATURE` | `0.2` | Low, deliberately. This is not a creative task. |
| `RAG_ENABLED` | `false` | Ground answers in MedlinePlus passages (needs the `rag` extra and a built index). |
| `RAG_TOP_K` | `4` | Passages put into the prompt per request. |
| `RAG_INDEX_DIR` | `data/rag` | Where `ai-doctor index build` writes the index. |

---

## Testing

**403 offline tests**, plus 8 live integration tests that are deselected by
default. The `ChatClient` protocol and the injectable `Transcriber` mean the
whole pipeline runs against fakes: no credentials, no network, and about 13
seconds (11.6 s, 13.4 s and 17.0 s over three runs of
`pytest -m "not integration"` on a Windows laptop, as reported by pytest).
Line coverage is 91% (`pytest -m "not integration" --cov=ai_doctor`). About
half of the uncovered lines are optional-extra paths: microphone recording,
ElevenLabs/gTTS, local Whisper, and the real embedding model, which the
integration tests exercise.

```bash
pip install -e ".[app,dev]"
pytest -m "not integration"                   # 402 passed, 1 skipped
pytest -m integration                         # live tests (Groq key, real embedder)
pytest --cov=ai_doctor --cov-report=term-missing
make lint && mypy                             # ruff over src tests training scripts eval
```

---

## Project layout

```
src/ai_doctor/
├── config.py            Settings (pydantic-settings); the only reader of env vars
├── schemas.py           DiagnosisReport, Condition, Urgency + rendering
├── prompts.py           System prompt, JSON contract, prompt assembly
├── exceptions.py        Typed error hierarchy
├── llm/                 Retrying Groq client + JSON recovery
├── modalities/          Image and audio normalisation
├── speech/              Whisper STT · gTTS/ElevenLabs TTS · mic capture
├── rag/                 Corpus loader, chunker, embedder, FAISS index, citation checks
├── core/engine.py       Multi-modal fusion, optional retrieval, validation
├── api/main.py          FastAPI service
├── ui/app.py            Gradio interface
└── cli.py               Command-line interface

eval/                    RAG eval: cases.jsonl, run_eval.py, RESULTS.md, review.md
training/                Objective 1 & 2 fine-tuning scripts + YAML configs
tests/                   411 tests (403 offline, 8 live)
docs/                    Architecture, datasets, training, API reference
assets/samples/          Sample voice notes and example queries
archive/prototypes/      The original scripts this project grew from
```

---

## Docker

```bash
docker build -t ai-doctor .
docker run --rm -p 7860:7860 --env-file .env ai-doctor          # UI
docker run --rm -p 8000:8000 --env-file .env ai-doctor serve    # API
```

---

## Credits

Built for the Project Work (21ADP76) course at the **Department of Artificial
Intelligence & Data Science, K.S. School of Engineering & Management, Bengaluru**
(affiliated to VTU, Belagavi), under the guidance of **Dr. Pavana H**, Assistant
Professor.

**Group 5**: Mohammed Faisal (1KG21AD029), Pranit Chatterjee (1KG21AD037),
Praveen A (1KG21AD041), Shriddhi Sinha (1KG21AD045).

The original presentation is preserved at
[`docs/assets/final-project-presentation.pdf`](docs/assets/final-project-presentation.pdf).

## License

[MIT](LICENSE).

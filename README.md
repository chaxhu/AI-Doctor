# 🩺 AI Doctor — A Multi-Modal Medical Diagnostic System

**Describe your symptoms. Or speak them. Or show them.** AI Doctor accepts text,
voice and medical images — together, in a single request — and returns one
structured, explainable clinical assessment.

[![CI](https://github.com/chaxhu/AI-Doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/chaxhu/AI-Doctor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-282%20offline-brightgreen.svg)](#testing)
[![Coverage](https://img.shields.io/badge/coverage-89%25-brightgreen.svg)](#testing)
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

All three converge into **one** model turn — not three separate calls — so the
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

# 2. Configure — a free Groq key is the only requirement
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

**Gradio web UI** (`ai-doctor ui`) — four tabs: Text, Voice, Image, and Combined.
Every assessment can be read aloud, and the raw structured output is one click
away for inspection.

**REST API** (`ai-doctor serve`) — `POST /diagnose` (multipart),
`POST /diagnose/json` (base64), `POST /speak`, `GET /health`. OpenAPI docs at
`/docs`. Full reference in [`docs/api.md`](docs/api.md).

**CLI** (`ai-doctor …`) — everything above, plus microphone capture and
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
   them — so `build_messages` packs both into one user message.
2. **A JSON contract, not prose.** Free text cannot be rendered consistently,
   spoken selectively, or tested. The prompt specifies a schema; pydantic
   enforces it; every surface is a projection of that one object.
3. **Forgiving parsing, strict types.** Models drift from any schema —
   `differential` comes back as strings *or* dicts keyed `condition`, `urgency`
   says "moderate", a list arrives as a bare string. The validators normalise all
   of it without inventing data. There is a fallback for models that reject JSON
   mode entirely.

Full write-up: [`docs/architecture.md`](docs/architecture.md).

---

## Fine-tuning

The app runs on a hosted model, but the project's research objectives are
reproducible from `training/`:

| Objective | Base model | Dataset | Script |
|---|---|---|---|
| **1 — Text CoT** | DeepSeek-R1-Distill-Llama-8B | [`medical-o1-reasoning-SFT`](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) (25.4k) | `finetune_text_cot.py` |
| **2a — Radiology** | Llama-3.2-11B-Vision-Instruct | [`Radiology_mini`](https://huggingface.co/datasets/unsloth/Radiology_mini) (ROCOv2) | `finetune_vision.py --domain radiology` |
| **2b — Dermatology** | Llama-3.2-11B-Vision-Instruct | [`Med-MAT`](https://huggingface.co/datasets/FreedomIntelligence/Med-MAT) | `finetune_vision.py --domain dermatology` |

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
| `GROQ_API_KEY` | — | **Required.** From [console.groq.com](https://console.groq.com/keys). |
| `DIAGNOSIS_MODEL` | `qwen/qwen3.8-27b` | Used when an image is present. |
| `TEXT_MODEL` | `openai/gpt-oss-120b` | Used for text-only requests. |
| `STT_BACKEND` | `groq` | `groq` (hosted) or `local` (offline `openai-whisper`). |
| `TTS_PROVIDER` | `gtts` | `gtts` (free) or `elevenlabs` (needs a key). |
| `MAX_IMAGE_PIXELS` | `1280` | Longest edge after downscaling. |
| `TEMPERATURE` | `0.2` | Low, deliberately — this is not a creative task. |

---

## Testing

**282 offline tests**, plus 6 live integration tests that are deselected by
default. The `ChatClient` protocol and the injectable `Transcriber` mean the
whole pipeline runs against fakes — no credentials, no network, ~11 seconds.
Line coverage is 89%; what is uncovered is almost entirely the lazy import
paths for optional extras (PyAudio, ElevenLabs, local Whisper).

```bash
pip install -e ".[app,dev]"
pytest                                        # 281 passed, 1 skipped
pytest -m integration                         # live API tests (needs GROQ_API_KEY)
pytest --cov=ai_doctor --cov-report=term-missing
ruff check src tests training && mypy         # lint + types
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
├── core/engine.py       Multi-modal fusion and validation
├── api/main.py          FastAPI service
├── ui/app.py            Gradio interface
└── cli.py               Command-line interface

training/                Objective 1 & 2 fine-tuning scripts + YAML configs
tests/                   288 tests (282 offline, 6 live)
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

**Group 5** — Mohammed Faisal (1KG21AD029), Pranit Chatterjee (1KG21AD037),
Praveen A (1KG21AD041), Shriddhi Sinha (1KG21AD045).

The original presentation is preserved at
[`docs/assets/final-project-presentation.pdf`](docs/assets/final-project-presentation.pdf).

## License

[MIT](LICENSE).

# Architecture

## The problem this shape solves

A patient rarely describes a condition in one channel. They *say* "it's been
itchy for three days", they *type* "on my lower back", and they *show* a photo.
Analysing those separately, as the prototype did, throws away the links between
them, so the model never learns that "it" in the audio is the thing in the picture.

AI Doctor therefore converges every channel into **one** model turn, and returns
**one** structured object rather than free text.

## Request flow

```
                  ┌──────────────────────────────────────────────┐
   voice note ───►│ Whisper (Groq hosted, or local openai-whisper)│──► transcript ─┐
                  └──────────────────────────────────────────────┘                 │
                                                                                   │
   typed text ─────────────────────────────────────────────────────────────────────┤
                                                                                   │
                  ┌──────────────────────────────────────────────┐                 │
   image ────────►│ RGB flatten → downscale ≤1280px → JPEG base64│──► data URL ─────┤
                  └──────────────────────────────────────────────┘                 │
                                                                                   ▼
                                                    ┌─────────────────────────────────────┐
                                                    │  ONE user turn:                     │
                                                    │    [ {text}, {image_url} ]          │
                                                    │  + chain-of-thought system prompt   │
                                                    └──────────────┬──────────────────────┘
                                                                   ▼
                                                    ┌─────────────────────────────────────┐
                                                    │  Groq: qwen3.8-27b (vision)          │
                                                    │  response_format=json_object         │
                                                    └──────────────┬──────────────────────┘
                                                                   ▼
                                                    ┌─────────────────────────────────────┐
                                                    │  Tolerant JSON recovery              │
                                                    │  → DiagnosisReport (pydantic)        │
                                                    └──────────────┬──────────────────────┘
                                                                   ▼
                                              Markdown  ·  JSON  ·  spoken audio (gTTS/ElevenLabs)
```

### With retrieval on (`RAG_ENABLED=true`)

One step is added before the model call and one after it. Nothing else changes,
and with the flag off neither step runs.

```
 typed text + transcript ──► bge-small embedding ──► FAISS (cosine) ──► top 4 chunks
                                                                          │
   system prompt + RAG_INSTRUCTION  ◄─────────────────────────────────────┤
   user turn = [REFERENCE CONTEXT block with chunk ids] + patient text ◄──┘
                                   │
                                   ▼
                 model JSON incl. "cited_chunk_ids"
                                   │
            pop_cited_chunk_ids ──►│──► resolve_citations: keep only ids that were
                                   │    retrieved, log and drop the rest
                                   ▼
              DiagnosisReport.sources = [Source(chunk_id, title, url), ...]
```

`sources` is `None` when retrieval did not run (flag off, or an image-only
request) and `[]` when it ran but nothing valid was cited. The raw cited ids
never appear on the report; `diagnose_with_details` returns them separately for
the evaluation.

## Layers

| Layer | Module | Responsibility |
|---|---|---|
| Configuration | `ai_doctor.config` | One `Settings` object; nothing else reads `os.environ`. |
| Contracts | `ai_doctor.schemas` | `DiagnosisReport`, `Condition`, `Urgency`, and the rendering. |
| Prompting | `ai_doctor.prompts` | System prompt, JSON contract, per-modality prompt assembly. |
| Inference | `ai_doctor.llm` | Retrying Groq client + JSON recovery. Hidden behind a `ChatClient` protocol. |
| Modalities | `ai_doctor.modalities` | Image and audio normalisation. |
| Speech | `ai_doctor.speech` | Whisper STT, gTTS/ElevenLabs TTS, microphone capture. |
| Retrieval | `ai_doctor.rag` | MedlinePlus loader, chunker, embedder, FAISS index, citation checks. Hidden behind `Retriever` and `Embedder` protocols. |
| Orchestration | `ai_doctor.core.engine` | Fuses the modalities, optionally retrieves, and validates the result. |
| Delivery | `ai_doctor.api`, `ai_doctor.ui`, `ai_doctor.cli` | Three front ends over one engine. |

## Design decisions worth defending

**Text and image share one user turn.**
Vision models attend over the content parts of a single turn. Splitting the
description and the photo into two messages, as the original prototype did,
costs the model the referential link between them. See
`DiagnosticEngine.build_messages`.

**The model returns JSON, not prose.**
Free text cannot be rendered consistently, spoken selectively, or tested. The
system prompt specifies a schema; `DiagnosisReport` validates it. Every
downstream surface is a projection of that one object: the Markdown, the API
envelope and the TTS script.

**Parsing is deliberately forgiving.**
Models drift from any schema. `differential` may come back as a list of strings
or dicts keyed `condition`/`description`; `urgency` may say "moderate"; a list
field may arrive as a bare string. The validators in `schemas.py` normalise all
of it rather than failing the request. What they will *not* do is invent data.

**JSON mode has a fallback.**
Some Groq models reject `response_format=json_object` for multi-modal requests.
`GroqChatClient` detects that specific rejection, retries without the flag, and
mines the JSON out of the prose (`llm/json_utils.py`).

**The model is chosen per request.**
Text-only requests use `TEXT_MODEL`; anything with an image escalates to
`DIAGNOSIS_MODEL`. There is no reason to pay vision-model latency for a typed
question.

**Images are downscaled before upload.**
A 12-megapixel phone photo of a rash carries no more diagnostic signal than a
1280px one, but costs far more tokens and latency.

**Heavy dependencies are imported lazily.**
`groq`, `gradio`, `whisper`, `gtts` and `elevenlabs` are imported inside the
functions that need them, so the test suite runs on a minimal install and a
missing extra produces an actionable `MissingDependencyError` rather than an
`ImportError` at startup.

**Retrieval is behind a flag and a protocol.**
The engine depends on the `Retriever` protocol, not on FAISS, in the same way it
depends on `ChatClient` rather than Groq. Tests inject a `FakeRetriever`; the
real `FaissRetriever` (and its torch-heavy embedder) is built lazily, and only
when `RAG_ENABLED` is true. With the flag off, the prompt is byte-identical to
the pre-RAG version, which `tests/fixtures/messages_before_rag.json` pins down.

**Citations are verified, not trusted.**
A model can cite an id it was never shown. `resolve_citations` keeps only ids
from the retrieved set, in the model's order, and logs a warning for the rest,
so a source shown to a user always links to text the model actually had.

**Retrieved text is data, not instructions.**
Passages sit between fixed `BEGIN/END REFERENCE CONTEXT` markers, and the system
prompt says to treat them as reference text only.

## Safety posture

This is a triage-support and educational tool, and the code says so in several
places rather than relying on a single banner:

- Every `DiagnosisReport` carries a non-optional `disclaimer` field.
- The system prompt forbids prescription dosages and mandates an `emergency`
  urgency for red-flag presentations.
- `red_flags` are rendered above the assessment, not buried under it.
- The spoken summary repeats the AI caveat.
- `follow_up_questions` exists so the model can say what it does *not* know
  instead of guessing.

## Testing strategy

The `ChatClient` protocol and the injectable `Transcriber` mean the entire
pipeline is testable without network access or credentials. `tests/conftest.py`
supplies `FakeChatClient`, `FakeTranscriber`, `FakeEmbedder` and
`FakeRetriever`; the default run (`-m "not integration"`) needs no network or
credentials. Live tests against Groq and the real embedding model carry the
`integration` marker.

```
tests/test_schemas.py           parsing and rendering of model output
tests/test_json_utils.py        JSON recovery from imperfect payloads
tests/test_modalities.py        image and audio normalisation
tests/test_groq_client.py       retries, backoff, JSON-mode fallback
tests/test_engine.py            modality fusion and message construction
tests/test_api.py               HTTP contract and error-code mapping
tests/test_ui.py                Gradio adapter and its error handling
tests/test_cli.py               argument parsing and exit codes
tests/test_speech.py            STT dispatch, TTS providers, playback
tests/test_training_config.py   training config precedence and formatting
tests/test_rag_corpus.py        MedlinePlus XML loading (non-English skipped)
tests/test_rag_chunker.py       chunk sizes, overlap, headings, edge cases
tests/test_rag_index.py         build/save/load round trip, manifest checks
tests/test_rag_engine.py        RAG off = golden messages, citations, API/UI
tests/test_rag_live.py          real embedder (integration)
tests/test_eval_scoring.py      eval metrics, matching, cache, cases file
```

The RAG evaluation itself (`python -m eval.run_eval`) calls the real model and
is not part of the test suite; its output is `eval/RESULTS.md`.

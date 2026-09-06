# Archive

The original prototype scripts this project grew from, kept for provenance.
**Nothing here is imported by the application** — the working code lives in
[`src/ai_doctor/`](../src/ai_doctor/).

| File | What it was | Where it went |
|---|---|---|
| `prototypes/brain_of_the_doctor.py` | Groq call + inline Markdown formatting | `core/engine.py`, `schemas.py`, `llm/groq_client.py` |
| `prototypes/brain_working.py` | Earlier draft that returned raw JSON | superseded by the above |
| `prototypes/voice_of_the_patient.py` | Mic recording + Groq Whisper | `speech/recorder.py`, `speech/stt.py` |
| `prototypes/voice_of_the_doctor.py` | gTTS + ElevenLabs, with module-level side effects | `speech/tts.py` |
| `prototypes/gradio_app.py` | Single-screen Gradio UI | `ui/app.py` |
| `prototypes/gradio_basic.py` | Plain-textbox variant | superseded |
| `prototypes/gradio_recent.py` | Custom-theme variant | superseded |
| `prototypes/gradio_before.py` | Live-transcription chat experiment | superseded |
| `Pipfile`, `Pipfile.lock` | Pipenv dependencies | `pyproject.toml`, `requirements.txt` |

## What changed, and why

These scripts worked, but they were written to demo rather than to run:

- **Module-level side effects.** `voice_of_the_doctor.py` called gTTS at import
  time and wrote an MP3 into the working directory as a side effect of being
  imported. Importing a module should not make network calls or touch the disk.
- **Text and image were sent as two separate user messages,** which costs a
  vision model the referential link between what the patient said and what they
  showed. They now share one turn.
- **`whisper.load_model("base")` ran at import,** downloading and loading a model
  even for text-only requests. Transcription backends are now lazy and swappable.
- **Model output was parsed with bare `data.get(...)`,** so any drift in the
  JSON shape silently produced an empty report. It is now validated into a typed
  `DiagnosisReport` with forgiving coercion.
- **`Media.SoundPlayer` cannot decode MP3** on Windows, so autoplay silently
  failed there. Playback now uses the WPF `MediaPlayer`.
- **Failures surfaced as raw tracebacks or stringified exceptions.** There is now
  a typed exception hierarchy mapped to sensible HTTP codes and CLI exit codes.
- **No tests, no configuration layer, no packaging.**

The behaviour these scripts demonstrated is preserved; the structure around it
is not.

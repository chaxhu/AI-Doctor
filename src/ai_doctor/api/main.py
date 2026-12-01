"""FastAPI service exposing the diagnostic engine over HTTP.

Run it with::

    ai-doctor serve
    # or: uvicorn ai_doctor.api.main:app --reload

Endpoints:

``GET  /health``          Liveness plus a report on which credentials are configured.
``POST /diagnose``        multipart/form-data: ``text``, ``image``, ``audio``.
``POST /diagnose/json``   application/json with base64-encoded media.
``POST /speak``           Render text to speech and stream back an MP3.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from ai_doctor import __version__
from ai_doctor.config import Settings, get_settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import (
    AIDoctorError,
    ConfigurationError,
    InvalidInputError,
    LLMError,
    MissingDependencyError,
    RetrievalError,
    SpeechSynthesisError,
    TranscriptionError,
)
from ai_doctor.logging_utils import configure_logging, get_logger
from ai_doctor.schemas import DiagnosisResponse
from ai_doctor.speech.tts import synthesize

logger = get_logger(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
"""Reject uploads above 25 MB before they reach the model."""

# Starlette renamed these two constants; the literals are stable across versions.
HTTP_413_CONTENT_TOO_LARGE = 413
HTTP_422_UNPROCESSABLE_CONTENT = 422

_engine: DiagnosticEngine | None = None


def get_engine() -> DiagnosticEngine:
    """FastAPI dependency returning the process-wide engine."""
    global _engine
    if _engine is None:
        _engine = DiagnosticEngine()
    return _engine


def set_engine(engine: DiagnosticEngine | None) -> None:
    """Swap the engine - used by the test suite to inject a fake."""
    global _engine
    _engine = engine


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    if not settings.groq_api_key:
        logger.warning(
            "GROQ_API_KEY is not set - /diagnose will return 503 until it is configured."
        )
    logger.info("AI Doctor API v%s ready.", __version__)
    yield


app = FastAPI(
    title="AI Doctor",
    version=__version__,
    summary="Multi-modal medical diagnostic assistant (text, image and voice).",
    description=__doc__,
    lifespan=lifespan,
)


# --- Schemas ---------------------------------------------------------------
class HealthResponse(BaseModel):
    """Liveness payload."""

    status: str = "ok"
    version: str = __version__
    diagnosis_model: str
    stt_backend: str
    groq_api_key_configured: bool
    elevenlabs_api_key_configured: bool
    rag_enabled: bool


class JsonDiagnoseRequest(BaseModel):
    """JSON request body, for clients that would rather not use multipart."""

    text: str | None = Field(default=None, description="The patient's typed description.")
    image_base64: str | None = Field(default=None, description="Base64-encoded image bytes.")
    audio_base64: str | None = Field(default=None, description="Base64-encoded audio bytes.")


class SpeakRequest(BaseModel):
    """Text to render as speech."""

    text: str = Field(min_length=1, max_length=5_000)
    provider: str | None = Field(
        default=None, description="'gtts' or 'elevenlabs'; defaults to the configured provider."
    )


# --- Helpers ---------------------------------------------------------------
async def _read_upload(upload: UploadFile | None, label: str) -> bytes | None:
    """Read an uploaded file, enforcing the size cap."""
    if upload is None:
        return None
    data = await upload.read()
    if not data:
        return None
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The {label} file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return data


def _decode_base64(value: str | None, label: str) -> bytes | None:
    if not value:
        return None
    # Tolerate data URLs: "data:image/png;base64,AAAA..."
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"The {label} field is not valid base64: {exc}",
        ) from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The {label} payload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return data or None


def _run_diagnosis(
    engine: DiagnosticEngine,
    *,
    text: str | None,
    image: bytes | None,
    audio: bytes | None,
) -> DiagnosisResponse:
    """Call the engine and translate its exceptions into HTTP responses."""
    try:
        report = engine.diagnose(text=text, image=image, audio=audio)
    except InvalidInputError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except TranscriptionError as exc:
        raise HTTPException(HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except (ConfigurationError, MissingDependencyError, RetrievalError) as exc:
        # RetrievalError here means RAG is on but the index is missing or stale.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except AIDoctorError as exc:  # pragma: no cover - defensive catch-all
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return DiagnosisResponse.from_report(report)


# --- Routes ----------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Report service liveness and which credentials are present."""
    return HealthResponse(
        diagnosis_model=settings.diagnosis_model,
        stt_backend=settings.stt_backend,
        groq_api_key_configured=bool(settings.groq_api_key),
        elevenlabs_api_key_configured=bool(settings.elevenlabs_api_key),
        rag_enabled=settings.rag_enabled,
    )


@app.post("/diagnose", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose(
    engine: Annotated[DiagnosticEngine, Depends(get_engine)],
    text: Annotated[str | None, Form(description="The patient's typed description.")] = None,
    image: Annotated[UploadFile | None, File(description="Medical image.")] = None,
    audio: Annotated[UploadFile | None, File(description="Voice note.")] = None,
) -> DiagnosisResponse:
    """Diagnose from any combination of typed text, an image and a voice note."""
    return _run_diagnosis(
        engine,
        text=text,
        image=await _read_upload(image, "image"),
        audio=await _read_upload(audio, "audio"),
    )


@app.post("/diagnose/json", response_model=DiagnosisResponse, tags=["diagnosis"])
def diagnose_json(
    payload: JsonDiagnoseRequest,
    engine: Annotated[DiagnosticEngine, Depends(get_engine)],
) -> DiagnosisResponse:
    """Same as ``/diagnose`` but with base64-encoded media in a JSON body."""
    return _run_diagnosis(
        engine,
        text=payload.text,
        image=_decode_base64(payload.image_base64, "image_base64"),
        audio=_decode_base64(payload.audio_base64, "audio_base64"),
    )


@app.post("/speak", tags=["speech"], response_class=FileResponse)
def speak(payload: SpeakRequest) -> Any:
    """Render ``text`` to speech and return it as an MP3."""
    directory = TemporaryDirectory(prefix="ai_doctor_tts_")
    output = Path(directory.name) / "speech.mp3"
    try:
        synthesize(payload.text, output, provider=payload.provider)  # type: ignore[arg-type]
    except (ConfigurationError, MissingDependencyError) as exc:
        directory.cleanup()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SpeechSynthesisError as exc:
        directory.cleanup()
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    # Delete the temp directory only once the file has been streamed out.
    return FileResponse(
        output,
        media_type="audio/mpeg",
        filename="ai-doctor.mp3",
        background=BackgroundTask(directory.cleanup),
    )


def run() -> None:
    """Entry point for ``ai-doctor serve``."""
    import uvicorn

    configure_logging()
    settings = get_settings()
    uvicorn.run(
        "ai_doctor.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    run()

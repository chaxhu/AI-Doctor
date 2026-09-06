"""Speech-to-text.

Two interchangeable backends:

``groq``  Hosted ``whisper-large-v3`` - fast, accurate, needs an API key.
``local`` ``openai-whisper`` running on this machine - offline, needs ffmpeg.

The backend is chosen by ``STT_BACKEND`` in the environment and can be
overridden per call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_doctor.config import Settings, STTBackend, get_settings
from ai_doctor.exceptions import MissingDependencyError, TranscriptionError
from ai_doctor.logging_utils import get_logger
from ai_doctor.modalities.audio import AudioInput, as_audio_file

logger = get_logger(__name__)


class Transcriber:
    """Turns patient audio into text.

    Args:
        settings: Configuration to use. Defaults to the process settings.
        backend: Override the configured backend for this instance.
    """

    def __init__(self, settings: Settings | None = None, backend: STTBackend | None = None) -> None:
        self._settings = settings or get_settings()
        self._backend: STTBackend = backend or self._settings.stt_backend
        self._local_model: Any = None
        self._groq_client: Any = None

    @property
    def backend(self) -> STTBackend:
        return self._backend

    def transcribe(self, audio: AudioInput, *, language: str = "en") -> str:
        """Transcribe ``audio`` and return the text, stripped of surrounding space.

        Raises:
            TranscriptionError: if the backend fails.
        """
        with as_audio_file(audio) as path:
            logger.info("Transcribing %s via the %s backend.", path.name, self._backend)
            if self._backend == "local":
                text = self._transcribe_local(path, language=language)
            else:
                text = self._transcribe_groq(path, language=language)

        text = (text or "").strip()
        if not text:
            raise TranscriptionError(
                "No speech was detected in the recording. Please record again and speak clearly."
            )
        return text

    # --- Backends ----------------------------------------------------------
    def _transcribe_groq(self, path: Path, *, language: str) -> str:
        if self._groq_client is None:
            try:
                from groq import Groq
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise MissingDependencyError("groq", "core", "Hosted transcription") from exc
            self._groq_client = Groq(
                api_key=self._settings.require_groq_api_key(),
                timeout=self._settings.request_timeout,
            )

        try:
            with path.open("rb") as handle:
                result = self._groq_client.audio.transcriptions.create(
                    model=self._settings.stt_model,
                    file=handle,
                    language=language,
                )
        except Exception as exc:  # noqa: BLE001 - SDK raises a wide range of errors
            raise TranscriptionError(f"Hosted transcription failed: {exc}") from exc

        return getattr(result, "text", "") or ""

    def _transcribe_local(self, path: Path, *, language: str) -> str:
        if self._local_model is None:
            try:
                import whisper
            except ImportError as exc:
                raise MissingDependencyError(
                    "openai-whisper", "local-stt", "Offline transcription"
                ) from exc
            name = self._settings.local_whisper_model
            logger.info("Loading local Whisper checkpoint %r (first run downloads it).", name)
            self._local_model = whisper.load_model(name)

        try:
            result = self._local_model.transcribe(str(path), language=language)
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Local transcription failed: {exc}") from exc

        return str(result.get("text", ""))


def transcribe(
    audio: AudioInput, *, language: str = "en", backend: STTBackend | None = None
) -> str:
    """Convenience wrapper: transcribe ``audio`` with a throwaway transcriber."""
    return Transcriber(backend=backend).transcribe(audio, language=language)

"""The diagnostic engine - where the three modalities are fused.

Flow for one request::

    audio ──► Whisper transcript ─┐
    text  ───────────────────────►├─► single multi-modal user turn ─► LLM ─► JSON
    image ──► downscaled JPEG ────┘                                         │
                                                                            ▼
                                                              DiagnosisReport

Text and image are deliberately packed into *one* user message rather than two.
Vision models attend over a single turn's content parts, so splitting them costs
the model the link between "the rash on my back" and the photo of it.
"""

from __future__ import annotations

import time
from typing import Any

from ai_doctor.config import Settings, get_settings
from ai_doctor.exceptions import InvalidInputError, LLMError, TranscriptionError
from ai_doctor.llm.groq_client import ChatClient, GroqChatClient, Message
from ai_doctor.logging_utils import get_logger
from ai_doctor.modalities import vision
from ai_doctor.modalities.audio import AudioInput
from ai_doctor.modalities.vision import ImageInput
from ai_doctor.prompts import SYSTEM_PROMPT, build_patient_message
from ai_doctor.schemas import DiagnosisReport, Modality
from ai_doctor.speech.stt import Transcriber

logger = get_logger(__name__)


class DiagnosticEngine:
    """Fuses text, image and voice input into a structured assessment.

    Args:
        settings: Configuration to use. Defaults to the process settings.
        client: LLM backend. Defaults to :class:`GroqChatClient`.
        transcriber: Speech-to-text backend. Defaults to :class:`Transcriber`.

    Example:
        >>> engine = DiagnosticEngine()                      # doctest: +SKIP
        >>> report = engine.diagnose(text="I have a rash")   # doctest: +SKIP
        >>> print(report.to_markdown())                      # doctest: +SKIP
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: ChatClient | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._transcriber = transcriber

    @property
    def client(self) -> ChatClient:
        """The LLM backend, constructed on first use."""
        if self._client is None:
            self._client = GroqChatClient(self.settings)
        return self._client

    @property
    def transcriber(self) -> Transcriber:
        """The speech-to-text backend, constructed on first use."""
        if self._transcriber is None:
            self._transcriber = Transcriber(self.settings)
        return self._transcriber

    # --- Public API --------------------------------------------------------
    def diagnose(
        self,
        *,
        text: str | None = None,
        image: ImageInput | None = None,
        audio: AudioInput | None = None,
        model: str | None = None,
    ) -> DiagnosisReport:
        """Produce a :class:`DiagnosisReport` from any combination of inputs.

        At least one of ``text``, ``image`` or ``audio`` must be supplied.

        Raises:
            InvalidInputError: if no usable input was given.
            TranscriptionError: if audio was given but could not be transcribed.
            LLMError: if the model call fails or returns unusable output.
        """
        started = time.perf_counter()

        transcript = self._maybe_transcribe(audio)
        modalities = self._modalities_used(text, image, audio)
        if not modalities:
            raise InvalidInputError(
                "Please describe your symptoms, upload an image, or record a voice note."
            )

        model = model or self._select_model(has_image=Modality.IMAGE in modalities)
        messages = self.build_messages(text=text, transcript=transcript, image=image)

        logger.info(
            "Running diagnosis with %s over %s.",
            model,
            ", ".join(m.value for m in modalities),
        )
        payload = self.client.complete_json(messages, model=model)

        report = self._to_report(payload)
        report.modalities_used = modalities
        report.transcript = transcript
        report.model = model
        report.latency_seconds = time.perf_counter() - started
        return report

    def build_messages(
        self,
        *,
        text: str | None = None,
        transcript: str | None = None,
        image: ImageInput | None = None,
    ) -> list[Message]:
        """Build the chat payload: one system turn, one multi-modal user turn."""
        has_image = image is not None
        patient_text = build_patient_message(text=text, transcript=transcript, has_image=has_image)

        # Text-only turns are sent as a plain string: text-only models (e.g.
        # gpt-oss) reject the list-of-parts form that vision models require.
        content: str | list[dict[str, Any]] = patient_text
        if image is not None:
            content = [
                {"type": "text", "text": patient_text},
                {
                    "type": "image_url",
                    "image_url": {"url": vision.to_data_url(image, self.settings)},
                },
            ]

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    # --- Internals ---------------------------------------------------------
    def _maybe_transcribe(self, audio: AudioInput | None) -> str | None:
        if audio is None:
            return None
        transcript = self.transcriber.transcribe(audio)
        logger.info("Transcript: %s", transcript)
        return transcript

    @staticmethod
    def _modalities_used(
        text: str | None, image: ImageInput | None, audio: AudioInput | None
    ) -> list[Modality]:
        used: list[Modality] = []
        if text and text.strip():
            used.append(Modality.TEXT)
        if image is not None:
            used.append(Modality.IMAGE)
        if audio is not None:
            used.append(Modality.AUDIO)
        return used

    def _select_model(self, *, has_image: bool) -> str:
        """Use the vision-capable model only when there is actually an image."""
        return self.settings.diagnosis_model if has_image else self.settings.text_model

    @staticmethod
    def _to_report(payload: dict[str, Any]) -> DiagnosisReport:
        """Validate the model's JSON, surfacing schema drift as an LLMError."""
        try:
            return DiagnosisReport.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - pydantic ValidationError and friends
            raise LLMError(
                f"The model returned JSON that does not match the expected schema: {exc}"
            ) from exc


__all__ = [
    "DiagnosticEngine",
    "InvalidInputError",
    "LLMError",
    "TranscriptionError",
]

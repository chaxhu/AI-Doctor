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

With ``RAG_ENABLED=true`` there is one extra step before the LLM call: the typed
text and transcript are used to retrieve MedlinePlus passages, which go into the
prompt with their ids. The ids the model cites are then checked against the
passages it was given, and only those become ``report.sources``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ai_doctor.config import Settings, get_settings
from ai_doctor.exceptions import InvalidInputError, LLMError, TranscriptionError
from ai_doctor.llm.groq_client import ChatClient, GroqChatClient, Message
from ai_doctor.logging_utils import get_logger
from ai_doctor.modalities import vision
from ai_doctor.modalities.audio import AudioInput
from ai_doctor.modalities.vision import ImageInput
from ai_doctor.prompts import build_patient_message, build_system_prompt
from ai_doctor.rag.base import RetrievedChunk, Retriever
from ai_doctor.rag.citations import pop_cited_chunk_ids, resolve_citations
from ai_doctor.rag.embedder import SentenceTransformerEmbedder
from ai_doctor.rag.faiss_retriever import FaissRetriever
from ai_doctor.schemas import DiagnosisReport, Modality
from ai_doctor.speech.stt import Transcriber

logger = get_logger(__name__)


@dataclass
class DiagnosisResult:
    """A report plus the retrieval details behind it, for evaluation and debugging.

    ``cited_chunk_ids`` is the model's citation list *before* validation, so the
    eval can measure how often the model cites ids it was never given. It is not
    part of :class:`DiagnosisReport` on purpose: the API and UI only ever show the
    validated ``report.sources``.
    """

    report: DiagnosisReport
    retrieved_chunks: list[RetrievedChunk] | None  # None means retrieval did not run
    cited_chunk_ids: list[str]


def build_retrieval_query(*, text: str | None, transcript: str | None) -> str:
    """The text to search the index with: what the patient typed plus what they said."""
    parts = [part.strip() for part in (text, transcript) if part and part.strip()]
    return "\n".join(parts)


class DiagnosticEngine:
    """Fuses text, image and voice input into a structured assessment.

    Args:
        settings: Configuration to use. Defaults to the process settings.
        client: LLM backend. Defaults to :class:`GroqChatClient`.
        transcriber: Speech-to-text backend. Defaults to :class:`Transcriber`.
        retriever: Reference-passage retriever, used only when ``rag_enabled`` is
            true. Defaults to a :class:`FaissRetriever` over ``rag_index_dir``.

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
        retriever: Retriever | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._transcriber = transcriber
        self._retriever = retriever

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

    @property
    def retriever(self) -> Retriever:
        """The retriever, loaded from the index on first use (so only when RAG is on)."""
        if self._retriever is None:
            embedder = SentenceTransformerEmbedder(self.settings.rag_embedding_model)
            self._retriever = FaissRetriever.from_directory(self.settings.rag_index_dir, embedder)
        return self._retriever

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
            RetrievalError: if RAG is on but the index cannot be loaded.
        """
        return self.diagnose_with_details(text=text, image=image, audio=audio, model=model).report

    def diagnose_with_details(
        self,
        *,
        text: str | None = None,
        image: ImageInput | None = None,
        audio: AudioInput | None = None,
        model: str | None = None,
    ) -> DiagnosisResult:
        """Like :meth:`diagnose`, but also return the retrieved chunks and raw citations."""
        started = time.perf_counter()

        transcript = self._maybe_transcribe(audio)
        modalities = self._modalities_used(text, image, audio)
        if not modalities:
            raise InvalidInputError(
                "Please describe your symptoms, upload an image, or record a voice note."
            )

        model = model or self._select_model(has_image=Modality.IMAGE in modalities)
        chunks = self._retrieve(text=text, transcript=transcript)
        messages = self.build_messages(
            text=text, transcript=transcript, image=image, context_chunks=chunks
        )

        logger.info(
            "Running diagnosis with %s over %s.",
            model,
            ", ".join(m.value for m in modalities),
        )
        payload = self.client.complete_json(messages, model=model)

        report, cited_ids = self._parse_response(payload, chunks)
        report.modalities_used = modalities
        report.transcript = transcript
        report.model = model
        report.latency_seconds = time.perf_counter() - started
        return DiagnosisResult(report=report, retrieved_chunks=chunks, cited_chunk_ids=cited_ids)

    def build_messages(
        self,
        *,
        text: str | None = None,
        transcript: str | None = None,
        image: ImageInput | None = None,
        context_chunks: list[RetrievedChunk] | None = None,
    ) -> list[Message]:
        """Build the chat payload: one system turn, one multi-modal user turn.

        Without ``context_chunks`` (RAG off, or nothing retrieved) the messages are
        exactly the same as they were before retrieval existed.
        """
        has_image = image is not None
        patient_text = build_patient_message(
            text=text, transcript=transcript, has_image=has_image, context_chunks=context_chunks
        )
        system_prompt = build_system_prompt(with_context=bool(context_chunks))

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
            {"role": "system", "content": system_prompt},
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

    def _retrieve(self, *, text: str | None, transcript: str | None) -> list[RetrievedChunk] | None:
        """Retrieve reference passages, or return None when retrieval should not run."""
        if not self.settings.rag_enabled:
            return None
        query = build_retrieval_query(text=text, transcript=transcript)
        if not query:
            # An image-only request. This version does not retrieve from images,
            # so we skip retrieval rather than search with an empty query.
            logger.info("RAG is on but there is no text to search with; skipping retrieval.")
            return None
        chunks = self.retriever.retrieve_chunks(query, self.settings.rag_top_k)
        logger.info("Retrieved %d chunk(s): %s", len(chunks), ", ".join(c.chunk_id for c in chunks))
        return chunks

    def _parse_response(
        self, payload: dict[str, Any], chunks: list[RetrievedChunk] | None
    ) -> tuple[DiagnosisReport, list[str]]:
        """Split the model's citations out of its JSON, then validate both."""
        payload = dict(payload)  # never mutate the client's dict
        cited_ids = pop_cited_chunk_ids(payload)
        # `sources` is filled in by us from validated citations, never by the model.
        payload.pop("sources", None)
        report = self._to_report(payload)
        if chunks is not None:
            report.sources = resolve_citations(cited_ids, chunks)
        return report, cited_ids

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
    "DiagnosisResult",
    "DiagnosticEngine",
    "InvalidInputError",
    "LLMError",
    "TranscriptionError",
]

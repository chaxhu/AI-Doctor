"""Shared fixtures and test doubles.

Nothing in the unit suite touches the network: the LLM and the transcriber are
replaced with the fakes defined here.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_doctor.config import Settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.llm.groq_client import Message
from ai_doctor.rag.base import RetrievedChunk

VALID_PAYLOAD: dict[str, Any] = {
    "diagnosis": "Allergic contact dermatitis",
    "reasoning": "Localised itch and erythema appearing over three days on an exposed area.",
    "differential": [
        {"name": "Atopic eczema", "confidence": 0.35, "rationale": "No history of atopy given."},
        {
            "name": "Tinea corporis",
            "confidence": 0.15,
            "rationale": "No annular scaling described.",
        },
    ],
    "symptoms": ["Itching of the back", "Redness of the skin"],
    "possible_causes": ["A new detergent or soap", "Nickel in clothing fasteners"],
    "recommended_actions": [
        "Stop using any product introduced in the last week",
        "Apply a fragrance-free emollient twice daily",
    ],
    "red_flags": ["Spreading redness with fever"],
    "follow_up_questions": ["Any new medication in the last month?"],
    "image_findings": [],
    "urgency": "routine",
}


class FakeChatClient:
    """A :class:`~ai_doctor.llm.groq_client.ChatClient` that returns canned JSON."""

    def __init__(self, payload: dict[str, Any] | None = None, error: Exception | None = None):
        self.payload = payload if payload is not None else dict(VALID_PAYLOAD)
        self.error = error
        self.calls: list[tuple[list[Message], str]] = []

    def complete_json(self, messages: list[Message], *, model: str) -> dict[str, Any]:
        self.calls.append((messages, model))
        if self.error is not None:
            raise self.error
        return self.payload

    @property
    def last_messages(self) -> list[Message]:
        assert self.calls, "The client was never called."
        return self.calls[-1][0]

    @property
    def last_model(self) -> str:
        assert self.calls, "The client was never called."
        return self.calls[-1][1]


class FakeTranscriber:
    """Stands in for Whisper."""

    def __init__(self, text: str = "my back has been itchy for three days"):
        self.text = text
        self.calls: list[Any] = []

    def transcribe(self, audio: Any, *, language: str = "en") -> str:
        self.calls.append(audio)
        return self.text


class FakeEmbedder:
    """A deterministic, offline stand-in for the sentence-transformers model.

    Each word is hashed into one of ``dimension`` buckets (a "hashed bag of
    words"), so texts that share words get similar vectors. That is enough to
    test retrieval end to end without downloading a model.
    """

    model_name = "fake-hashing-embedder"

    def __init__(self, dimension: int = 256):
        self._dimension = dimension
        self.queries: list[str] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        self.queries.append(text)
        return self._vector(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimension, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self._dimension
            vector[bucket] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector


class FakeRetriever:
    """A :class:`~ai_doctor.rag.base.Retriever` that returns a fixed list of chunks."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self.chunks = chunks if chunks is not None else []
        self.queries: list[tuple[str, int]] = []

    def retrieve_chunks(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.queries.append((query, top_k))
        return self.chunks[:top_k]


FIXTURES = Path(__file__).resolve().parent / "fixtures"
TINY_CORPUS = FIXTURES / "mplus_tiny.xml"


@pytest.fixture
def settings() -> Settings:
    """Settings with a dummy key, isolated from the developer's real .env."""
    return Settings(
        groq_api_key="test-key-not-real",
        elevenlabs_api_key=None,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def fake_client() -> FakeChatClient:
    return FakeChatClient()


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def engine(settings: Settings, fake_client: FakeChatClient, fake_transcriber: FakeTranscriber):
    """An engine wired entirely to test doubles."""
    return DiagnosticEngine(settings=settings, client=fake_client, transcriber=fake_transcriber)


@pytest.fixture
def sample_image():
    """A small in-memory RGB image."""
    from PIL import Image

    return Image.new("RGB", (64, 48), (210, 120, 110))


@pytest.fixture
def sample_image_bytes(sample_image) -> bytes:
    """The same image encoded as PNG bytes, as an HTTP upload would arrive."""
    buffer = io.BytesIO()
    sample_image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def sample_recording() -> tuple[int, Any]:
    """A one-second 440 Hz tone in Gradio's ``(sample_rate, samples)`` shape."""
    import numpy as np

    rate = 16_000
    t = np.linspace(0.0, 1.0, rate, endpoint=False)
    return rate, (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

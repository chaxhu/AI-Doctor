"""Shared fixtures and test doubles.

Nothing in the unit suite touches the network: the LLM and the transcriber are
replaced with the fakes defined here.
"""

from __future__ import annotations

import io
from typing import Any

import pytest

from ai_doctor.config import Settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.llm.groq_client import Message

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

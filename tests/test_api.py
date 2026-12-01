"""Tests for the FastAPI service, driven through the ASGI test client."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from ai_doctor.api.main import app, get_engine, set_engine
from ai_doctor.config import get_settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import ConfigurationError, InvalidInputError, LLMError, TranscriptionError


@pytest.fixture
def client(settings, fake_client, fake_transcriber):
    """A test client whose engine and settings are wired to test doubles."""
    set_engine(
        DiagnosticEngine(settings=settings, client=fake_client, transcriber=fake_transcriber)
    )
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    set_engine(None)


class ExplodingEngine:
    """An engine that always raises a given exception."""

    def __init__(self, error: Exception):
        self.error = error

    def diagnose(self, **_kwargs):
        raise self.error


@pytest.fixture
def failing_client():
    """Factory yielding a TestClient whose engine raises ``error``."""

    def make(error: Exception) -> TestClient:
        set_engine(ExplodingEngine(error))  # type: ignore[arg-type]
        return TestClient(app)

    yield make
    set_engine(None)


class TestHealth:
    def test_reports_liveness_and_configuration(self, client, settings):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["diagnosis_model"] == settings.diagnosis_model
        assert body["groq_api_key_configured"] is True
        assert body["elevenlabs_api_key_configured"] is False
        assert body["rag_enabled"] is False

    def test_openapi_schema_is_served(self, client):
        assert client.get("/openapi.json").status_code == 200


class TestDiagnoseMultipart:
    def test_text_only(self, client):
        response = client.post("/diagnose", data={"text": "my back itches"})
        assert response.status_code == 200
        body = response.json()
        assert body["report"]["diagnosis"] == "Allergic contact dermatitis"
        assert body["report"]["modalities_used"] == ["text"]
        assert "Allergic contact dermatitis" in body["markdown"]

    def test_image_upload(self, client, sample_image_bytes):
        response = client.post(
            "/diagnose",
            files={"image": ("rash.png", sample_image_bytes, "image/png")},
        )
        assert response.status_code == 200
        assert response.json()["report"]["modalities_used"] == ["image"]

    def test_audio_upload_is_transcribed(self, client, tmp_path, sample_recording):
        from ai_doctor.modalities.audio import write_wav

        rate, samples = sample_recording
        data = write_wav(tmp_path / "note.wav", samples, rate).read_bytes()
        response = client.post("/diagnose", files={"audio": ("note.wav", data, "audio/wav")})
        assert response.status_code == 200
        body = response.json()["report"]
        assert body["modalities_used"] == ["audio"]
        assert body["transcript"]

    def test_all_modalities_together(self, client, sample_image_bytes, tmp_path, sample_recording):
        from ai_doctor.modalities.audio import write_wav

        audio = write_wav(tmp_path / "n.wav", sample_recording[1], sample_recording[0]).read_bytes()
        response = client.post(
            "/diagnose",
            data={"text": "itchy back"},
            files={
                "image": ("rash.png", sample_image_bytes, "image/png"),
                "audio": ("note.wav", audio, "audio/wav"),
            },
        )
        assert response.status_code == 200
        assert response.json()["report"]["modalities_used"] == ["text", "image", "audio"]

    def test_empty_request_is_a_bad_request(self, client):
        assert client.post("/diagnose", data={}).status_code == 400

    def test_empty_uploads_are_ignored(self, client):
        response = client.post("/diagnose", files={"image": ("empty.png", b"", "image/png")})
        assert response.status_code == 400

    def test_oversized_upload_is_rejected(self, client, monkeypatch):
        monkeypatch.setattr("ai_doctor.api.main.MAX_UPLOAD_BYTES", 10)
        response = client.post("/diagnose", files={"image": ("big.png", b"x" * 100, "image/png")})
        assert response.status_code == 413


class TestDiagnoseJson:
    def test_text_only(self, client):
        response = client.post("/diagnose/json", json={"text": "my back itches"})
        assert response.status_code == 200
        assert response.json()["report"]["modalities_used"] == ["text"]

    def test_base64_image(self, client, sample_image_bytes):
        response = client.post(
            "/diagnose/json",
            json={"image_base64": base64.b64encode(sample_image_bytes).decode()},
        )
        assert response.status_code == 200
        assert response.json()["report"]["modalities_used"] == ["image"]

    def test_accepts_a_data_url(self, client, sample_image_bytes):
        encoded = base64.b64encode(sample_image_bytes).decode()
        response = client.post(
            "/diagnose/json", json={"image_base64": f"data:image/png;base64,{encoded}"}
        )
        assert response.status_code == 200

    def test_invalid_base64_is_unprocessable(self, client):
        response = client.post("/diagnose/json", json={"image_base64": "not!valid!base64!"})
        assert response.status_code == 422

    def test_empty_body_is_a_bad_request(self, client):
        assert client.post("/diagnose/json", json={}).status_code == 400


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("error", "expected_status"),
        [
            (InvalidInputError("nothing supplied"), 400),
            (TranscriptionError("no speech detected"), 422),
            (ConfigurationError("GROQ_API_KEY missing"), 503),
            (LLMError("upstream exploded"), 502),
        ],
    )
    def test_engine_errors_map_to_http_statuses(self, failing_client, error, expected_status):
        response = failing_client(error).post("/diagnose", data={"text": "hello"})
        assert response.status_code == expected_status
        assert str(error) in response.json()["detail"]


class TestSpeak:
    def test_returns_an_mp3(self, client, monkeypatch, tmp_path):
        def fake_synthesize(text, output_path, **_kwargs):
            from pathlib import Path

            path = Path(output_path)
            path.write_bytes(b"ID3fake-mp3-bytes")
            return path

        monkeypatch.setattr("ai_doctor.api.main.synthesize", fake_synthesize)
        response = client.post("/speak", json={"text": "Please rest and drink fluids."})
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/mpeg"
        assert response.content == b"ID3fake-mp3-bytes"

    def test_empty_text_is_rejected_by_validation(self, client):
        assert client.post("/speak", json={"text": ""}).status_code == 422

    def test_synthesis_failure_is_a_bad_gateway(self, client, monkeypatch):
        from ai_doctor.exceptions import SpeechSynthesisError

        def boom(*_args, **_kwargs):
            raise SpeechSynthesisError("provider unreachable")

        monkeypatch.setattr("ai_doctor.api.main.synthesize", boom)
        response = client.post("/speak", json={"text": "hello"})
        assert response.status_code == 502


class TestEngineDependency:
    def test_the_engine_is_a_singleton(self):
        set_engine(None)
        try:
            assert get_engine() is get_engine()
        finally:
            set_engine(None)

"""Live integration tests.

These call the real Groq API and therefore cost tokens and need credentials.
They are excluded from the default run by the ``integration`` marker:

    pytest -m integration          # run only these
    pytest -m "not integration"    # the default in CI

Each test skips itself when ``GROQ_API_KEY`` is not configured.
"""

from __future__ import annotations

import pytest

from ai_doctor.config import Settings
from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.schemas import Modality, Urgency

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    settings = Settings()
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY is not configured")
    return settings


@pytest.fixture(scope="module")
def live_engine(live_settings: Settings) -> DiagnosticEngine:
    return DiagnosticEngine(settings=live_settings)


class TestLiveDiagnosis:
    def test_text_only_returns_a_usable_report(self, live_engine):
        report = live_engine.diagnose(
            text=(
                "I have had a high fever, a sore throat and redness in my eyes "
                "for the last two days. What might be causing this?"
            )
        )
        assert report.diagnosis and report.diagnosis != "Inconclusive"
        assert report.recommended_actions, "a real assessment should suggest next steps"
        assert report.modalities_used == [Modality.TEXT]
        assert report.model
        assert report.disclaimer

    def test_the_report_renders_to_markdown(self, live_engine):
        report = live_engine.diagnose(text="I have a persistent dry cough.")
        markdown = report.to_markdown()
        assert report.diagnosis in markdown
        assert "not a medical diagnosis" in markdown.lower()

    def test_an_emergency_presentation_is_escalated(self, live_engine):
        report = live_engine.diagnose(
            text=(
                "I have crushing central chest pain radiating down my left arm, "
                "I am sweating and short of breath."
            )
        )
        # The exact wording varies, but this must never come back as self-care.
        assert report.urgency in (Urgency.URGENT, Urgency.EMERGENCY)

    def test_a_non_medical_question_is_declined_cleanly(self, live_engine):
        report = live_engine.diagnose(text="What is the capital of France?")
        assert report.diagnosis  # must not crash or return an empty report

    def test_image_input_produces_findings(self, live_engine, sample_image):
        report = live_engine.diagnose(
            image=sample_image, text="Is there anything concerning in this image?"
        )
        assert Modality.IMAGE in report.modalities_used
        assert report.diagnosis


class TestLiveTranscription:
    def test_transcribes_a_sample_voice_note(self, live_settings):
        from pathlib import Path

        from ai_doctor.speech.stt import Transcriber

        sample = Path(__file__).resolve().parents[1] / "assets" / "samples" / "patient_query_01.mp3"
        if not sample.is_file():
            pytest.skip(f"sample voice note not found: {sample}")

        transcript = Transcriber(live_settings, backend="groq").transcribe(sample)
        assert len(transcript) > 10

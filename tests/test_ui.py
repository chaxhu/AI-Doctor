"""Tests for the Gradio adapter layer.

``UIController`` deliberately does not import gradio, so its error handling can
be tested without the UI dependency installed. The one test that builds the
actual interface is skipped when gradio is absent.
"""

from __future__ import annotations

import pytest

from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import InvalidInputError, LLMError
from ai_doctor.ui.app import UIController
from tests.conftest import FakeChatClient, FakeTranscriber


@pytest.fixture
def controller(settings, fake_client, fake_transcriber) -> UIController:
    engine = DiagnosticEngine(settings=settings, client=fake_client, transcriber=fake_transcriber)
    return UIController(engine=engine, settings=settings)


def _failing_controller(settings, error: Exception) -> UIController:
    engine = DiagnosticEngine(
        settings=settings, client=FakeChatClient(error=error), transcriber=FakeTranscriber()
    )
    return UIController(engine=engine, settings=settings)


class TestDiagnose:
    def test_returns_markdown_json_and_speech_text(self, controller):
        markdown, payload, speech = controller.diagnose(text="my back itches")
        assert "Allergic contact dermatitis" in markdown
        assert payload["diagnosis"] == "Allergic contact dermatitis"
        assert "Allergic contact dermatitis" in speech

    def test_json_output_is_serialisable(self, controller):
        import json

        _markdown, payload, _speech = controller.diagnose(text="my back itches")
        assert json.loads(json.dumps(payload))["urgency"] == "routine"

    def test_image_input(self, controller, sample_image):
        _markdown, payload, _speech = controller.diagnose(image=sample_image)
        assert payload["modalities_used"] == ["image"]

    def test_empty_text_becomes_no_input(self, controller):
        markdown, payload, speech = controller.diagnose(text="")
        assert "Could not complete" in markdown
        assert payload is None
        assert speech == ""

    def test_known_errors_render_as_a_friendly_message(self, settings):
        controller = _failing_controller(settings, LLMError("upstream is down"))
        markdown, payload, speech = controller.diagnose(text="hello")
        assert "Could not complete the assessment" in markdown
        assert "upstream is down" in markdown
        assert payload is None and speech == ""

    def test_unexpected_errors_do_not_escape_to_gradio(self, settings):
        controller = _failing_controller(settings, RuntimeError("something exploded"))
        markdown, payload, speech = controller.diagnose(text="hello")
        assert "Unexpected error" in markdown
        assert "something exploded" in markdown
        assert payload is None and speech == ""

    def test_input_errors_are_reported_not_raised(self, settings):
        controller = _failing_controller(settings, InvalidInputError("nothing given"))
        markdown, _payload, _speech = controller.diagnose(text="hello")
        assert "nothing given" in markdown


class TestReadAloud:
    def test_synthesises_the_assessment(self, controller, monkeypatch):
        monkeypatch.setattr(
            "ai_doctor.ui.app.synthesize",
            lambda _text, path, **_kw: (path.write_bytes(b"ID3x"), path)[-1],
        )
        path = controller.read_aloud("Please rest and drink fluids.")
        assert path is not None and path.endswith(".mp3")

    def test_each_call_writes_a_distinct_file(self, controller, monkeypatch):
        monkeypatch.setattr(
            "ai_doctor.ui.app.synthesize",
            lambda _text, path, **_kw: (path.write_bytes(b"ID3x"), path)[-1],
        )
        assert controller.read_aloud("one") != controller.read_aloud("two")

    @pytest.mark.parametrize("text", ["", "   ", None])
    def test_empty_text_returns_nothing(self, controller, text):
        assert controller.read_aloud(text) is None

    def test_synthesis_failure_returns_none_instead_of_raising(self, controller, monkeypatch):
        from ai_doctor.exceptions import SpeechSynthesisError

        def boom(*_args, **_kwargs):
            raise SpeechSynthesisError("no network")

        monkeypatch.setattr("ai_doctor.ui.app.synthesize", boom)
        assert controller.read_aloud("hello") is None


class TestBuildUI:
    def test_the_interface_builds(self, controller):
        gradio = pytest.importorskip("gradio", reason="the 'ui' extra is not installed")
        from ai_doctor.ui.app import build_ui

        demo = build_ui(controller)
        assert isinstance(demo, gradio.Blocks)

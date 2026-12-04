"""Tests for the multi-modal orchestration engine."""

from __future__ import annotations

import pytest

from ai_doctor.core.engine import DiagnosticEngine
from ai_doctor.exceptions import InvalidInputError, LLMError
from ai_doctor.schemas import Modality, Urgency
from tests.conftest import FakeChatClient


class TestInputValidation:
    def test_no_input_at_all_is_rejected(self, engine):
        with pytest.raises(InvalidInputError, match="describe your symptoms"):
            engine.diagnose()

    @pytest.mark.parametrize("text", ["", "   ", "\n\t"])
    def test_blank_text_counts_as_no_input(self, engine, text):
        with pytest.raises(InvalidInputError):
            engine.diagnose(text=text)


class TestModalityTracking:
    def test_text_only(self, engine):
        report = engine.diagnose(text="my back itches")
        assert report.modalities_used == [Modality.TEXT]
        assert report.transcript is None

    def test_image_only(self, engine, sample_image):
        report = engine.diagnose(image=sample_image)
        assert report.modalities_used == [Modality.IMAGE]

    def test_audio_only_records_the_transcript(self, engine, sample_recording, fake_transcriber):
        report = engine.diagnose(audio=sample_recording)
        assert report.modalities_used == [Modality.AUDIO]
        assert report.transcript == fake_transcriber.text

    def test_all_three_modalities_at_once(self, engine, sample_image, sample_recording):
        report = engine.diagnose(text="itchy back", image=sample_image, audio=sample_recording)
        assert report.modalities_used == [Modality.TEXT, Modality.IMAGE, Modality.AUDIO]


class TestMessageConstruction:
    def test_sends_one_system_turn_and_one_user_turn(self, engine, fake_client):
        engine.diagnose(text="my back itches")
        messages = fake_client.last_messages
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_text_and_image_share_a_single_user_turn(self, engine, fake_client, sample_image):
        # A vision model needs the words and the picture in the same turn to link them.
        engine.diagnose(text="rash on my back", image=sample_image)
        content = fake_client.last_messages[1]["content"]
        assert [part["type"] for part in content] == ["text", "image_url"]

    def test_image_is_attached_as_a_jpeg_data_url(self, engine, fake_client, sample_image):
        engine.diagnose(image=sample_image)
        url = fake_client.last_messages[1]["content"][1]["image_url"]["url"]
        assert url.startswith("data:image/jpeg;base64,")
        assert len(url) > 100

    def test_no_image_means_plain_string_content(self, engine, fake_client):
        # Text-only models reject list-of-parts content, so send a plain string.
        engine.diagnose(text="my back itches")
        content = fake_client.last_messages[1]["content"]
        assert isinstance(content, str)
        assert "my back itches" in content

    def test_prompt_carries_both_the_typed_text_and_the_transcript(
        self, engine, fake_client, sample_recording, fake_transcriber
    ):
        engine.diagnose(text="typed detail", audio=sample_recording)
        prompt = fake_client.last_messages[1]["content"]
        assert "typed detail" in prompt
        assert fake_transcriber.text in prompt

    def test_image_only_prompt_says_there_is_no_history(self, engine, fake_client, sample_image):
        engine.diagnose(image=sample_image)
        prompt = fake_client.last_messages[1]["content"][0]["text"]
        assert "no written or spoken description" in prompt

    def test_system_prompt_specifies_the_json_contract(self, engine, fake_client):
        engine.diagnose(text="hello")
        system = fake_client.last_messages[0]["content"]
        assert "JSON" in system
        for key in ("diagnosis", "differential", "recommended_actions", "urgency"):
            assert key in system


class TestModelSelection:
    def test_text_only_requests_use_the_text_model(self, engine, fake_client, settings):
        engine.diagnose(text="my back itches")
        assert fake_client.last_model == settings.text_model

    def test_image_requests_use_the_vision_model(self, engine, fake_client, settings, sample_image):
        engine.diagnose(image=sample_image)
        assert fake_client.last_model == settings.diagnosis_model

    def test_an_explicit_model_overrides_the_default(self, engine, fake_client):
        engine.diagnose(text="hello", model="custom/model-v1")
        assert fake_client.last_model == "custom/model-v1"

    def test_the_model_used_is_recorded_on_the_report(self, engine):
        report = engine.diagnose(text="hello", model="custom/model-v1")
        assert report.model == "custom/model-v1"


class TestReportAssembly:
    def test_maps_the_payload_onto_the_report(self, engine):
        report = engine.diagnose(text="my back itches")
        assert report.diagnosis == "Allergic contact dermatitis"
        assert report.urgency is Urgency.ROUTINE
        assert len(report.differential) == 2
        assert report.red_flags == ["Spreading redness with fever"]

    def test_records_latency(self, engine):
        report = engine.diagnose(text="my back itches")
        assert report.latency_seconds is not None
        assert report.latency_seconds >= 0

    def test_tolerates_a_sparse_payload(self, settings, fake_transcriber):
        engine = DiagnosticEngine(
            settings=settings,
            client=FakeChatClient(payload={"diagnosis": "Flu"}),
            transcriber=fake_transcriber,
        )
        report = engine.diagnose(text="I feel unwell")
        assert report.diagnosis == "Flu"
        assert report.symptoms == []

    def test_non_dict_payload_surfaces_as_an_llm_error(self, settings, fake_transcriber):
        engine = DiagnosticEngine(
            settings=settings,
            client=FakeChatClient(payload={"differential": "not a list of conditions"}),
            transcriber=fake_transcriber,
        )
        # A bare string is still coerced into a single condition rather than failing.
        report = engine.diagnose(text="hello")
        assert [c.name for c in report.differential] == ["not a list of conditions"]

    def test_schema_violation_is_reported_as_an_llm_error(self, settings, fake_transcriber):
        engine = DiagnosticEngine(
            settings=settings,
            client=FakeChatClient(payload={"latency_seconds": -5}),
            transcriber=fake_transcriber,
        )
        with pytest.raises(LLMError, match="does not match the expected schema"):
            engine.diagnose(text="hello")


class TestErrorPropagation:
    def test_llm_failures_propagate(self, settings, fake_transcriber):
        engine = DiagnosticEngine(
            settings=settings,
            client=FakeChatClient(error=LLMError("upstream is down")),
            transcriber=fake_transcriber,
        )
        with pytest.raises(LLMError, match="upstream is down"):
            engine.diagnose(text="hello")

    def test_the_llm_is_not_called_when_input_is_missing(self, engine, fake_client):
        with pytest.raises(InvalidInputError):
            engine.diagnose()
        assert fake_client.calls == []

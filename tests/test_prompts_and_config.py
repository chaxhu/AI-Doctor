"""Tests for prompt assembly and settings resolution."""

from __future__ import annotations

import json

import pytest

from ai_doctor.config import Settings, get_settings, reload_settings
from ai_doctor.exceptions import ConfigurationError
from ai_doctor.prompts import RESPONSE_SCHEMA, SYSTEM_PROMPT, build_patient_message
from ai_doctor.schemas import DiagnosisReport


class TestSystemPrompt:
    def test_contains_the_json_contract(self):
        assert "JSON" in SYSTEM_PROMPT
        assert json.dumps(RESPONSE_SCHEMA, indent=2) in SYSTEM_PROMPT

    def test_advertises_the_chain_of_thought_procedure(self):
        assert "step by step" in SYSTEM_PROMPT.lower()

    def test_includes_the_emergency_safety_rule(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "emergency" in lowered
        assert "dosage" in lowered

    def test_every_advertised_key_exists_on_the_report_model(self):
        # The prompt and the schema must not drift apart.
        report_fields = set(DiagnosisReport.model_fields)
        assert set(RESPONSE_SCHEMA) <= report_fields


class TestBuildPatientMessage:
    def test_typed_text_is_quoted_into_the_prompt(self):
        prompt = build_patient_message(text="my throat hurts")
        assert "my throat hurts" in prompt
        assert "typed" in prompt

    def test_transcript_is_flagged_as_machine_generated(self):
        prompt = build_patient_message(transcript="my throat hurts")
        assert "transcription errors" in prompt
        assert "spoken" in prompt

    def test_text_and_transcript_both_appear(self):
        prompt = build_patient_message(text="typed part", transcript="spoken part")
        assert "typed part" in prompt
        assert "spoken part" in prompt

    def test_image_adds_the_image_instruction(self):
        assert "image_findings" in build_patient_message(text="hi", has_image=True)

    def test_no_image_omits_the_image_instruction(self):
        assert "image_findings" not in build_patient_message(text="hi")

    def test_image_without_any_text_explains_the_gap(self):
        prompt = build_patient_message(has_image=True)
        assert "no written or spoken description" in prompt

    @pytest.mark.parametrize("blank", ["", "   ", None])
    def test_blank_text_is_treated_as_absent(self, blank):
        assert "The patient provided no information." in build_patient_message(text=blank)

    def test_always_closes_with_the_output_instruction(self):
        assert build_patient_message(text="hi").rstrip().endswith("required schema.")


class TestSettings:
    def test_defaults_are_sane(self):
        settings = Settings(_env_file=None)  # type: ignore[call-arg]
        assert settings.stt_backend == "groq"
        assert settings.tts_provider == "gtts"
        assert 0 <= settings.temperature <= 2
        assert settings.max_image_pixels > 0

    def test_reads_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "env-key")
        monkeypatch.setenv("TEMPERATURE", "0.9")
        monkeypatch.setenv("STT_BACKEND", "local")
        settings = Settings(_env_file=None)  # type: ignore[call-arg]
        assert settings.groq_api_key == "env-key"
        assert settings.temperature == 0.9
        assert settings.stt_backend == "local"

    def test_log_level_is_upper_cased(self):
        assert Settings(log_level="debug", _env_file=None).log_level == "DEBUG"  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        ("field", "value"),
        [("temperature", 5.0), ("max_tokens", 0), ("api_port", 0), ("jpeg_quality", 200)],
    )
    def test_out_of_range_values_are_rejected(self, field, value):
        with pytest.raises(ValueError):
            Settings(**{field: value}, _env_file=None)  # type: ignore[call-arg]

    def test_unknown_environment_variables_are_ignored(self, monkeypatch):
        monkeypatch.setenv("SOME_UNRELATED_TOOL_KEY", "value")
        assert Settings(_env_file=None)  # type: ignore[call-arg]

    def test_missing_groq_key_raises_an_actionable_error(self):
        settings = Settings(groq_api_key=None, _env_file=None)  # type: ignore[call-arg]
        with pytest.raises(ConfigurationError, match="console.groq.com"):
            settings.require_groq_api_key()

    def test_missing_elevenlabs_key_suggests_the_free_backend(self):
        settings = Settings(elevenlabs_api_key=None, _env_file=None)  # type: ignore[call-arg]
        with pytest.raises(ConfigurationError, match="TTS_PROVIDER=gtts"):
            settings.require_elevenlabs_api_key()

    def test_present_keys_are_returned(self):
        settings = Settings(groq_api_key="abc", elevenlabs_api_key="def", _env_file=None)  # type: ignore[call-arg]
        assert settings.require_groq_api_key() == "abc"
        assert settings.require_elevenlabs_api_key() == "def"

    def test_get_settings_is_cached(self):
        assert get_settings() is get_settings()

    def test_reload_settings_rebuilds_the_singleton(self):
        first = get_settings()
        try:
            assert reload_settings() is not first
        finally:
            reload_settings()

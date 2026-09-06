"""Tests for the tolerant parsing of model output into a DiagnosisReport."""

from __future__ import annotations

import pytest

from ai_doctor.schemas import Condition, DiagnosisReport, Modality, Urgency


class TestUrgency:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("emergency", Urgency.EMERGENCY),
            ("EMERGENCY", Urgency.EMERGENCY),
            ("self-care", Urgency.SELF_CARE),
            ("self care", Urgency.SELF_CARE),
            ("moderate", Urgency.ROUTINE),
            ("high", Urgency.URGENT),
            ("critical", Urgency.EMERGENCY),
            ("something unmapped", Urgency.UNKNOWN),
            (None, Urgency.UNKNOWN),
            (42, Urgency.UNKNOWN),
        ],
    )
    def test_coerces_free_text_labels(self, raw, expected):
        assert Urgency.coerce(raw) is expected

    def test_every_level_has_a_label_and_badge(self):
        for level in Urgency:
            assert level.label
            assert level.badge


class TestCondition:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(0.75, 0.75), (75, 0.75), ("75%", 0.75), ("0.5", 0.5), ("high", 0.8), (150, 1.0)],
    )
    def test_confidence_normalises_to_a_unit_interval(self, raw, expected):
        assert Condition(name="x", confidence=raw).confidence == pytest.approx(expected)

    @pytest.mark.parametrize("raw", ["", None, "not a number"])
    def test_unparseable_confidence_becomes_none(self, raw):
        assert Condition(name="x", confidence=raw).confidence is None

    def test_accepts_a_bare_string(self):
        condition = Condition.coerce("Migraine")
        assert condition is not None
        assert condition.name == "Migraine"

    def test_accepts_alternative_key_names(self):
        # This is the shape the prototype's model actually returned.
        condition = Condition.coerce(
            {"condition": "Conjunctivitis", "description": "Red eyes", "probability": "60%"}
        )
        assert condition is not None
        assert condition.name == "Conjunctivitis"
        assert condition.rationale == "Red eyes"
        assert condition.confidence == pytest.approx(0.6)

    @pytest.mark.parametrize("raw", ["", "   ", {}, {"description": "no name"}, 7])
    def test_unusable_entries_are_dropped(self, raw):
        assert Condition.coerce(raw) is None


class TestDiagnosisReport:
    def test_parses_a_well_formed_payload(self):
        report = DiagnosisReport.model_validate(
            {
                "diagnosis": "Migraine",
                "symptoms": ["headache"],
                "urgency": "routine",
                "differential": [{"name": "Tension headache", "confidence": 0.4}],
            }
        )
        assert report.diagnosis == "Migraine"
        assert report.urgency is Urgency.ROUTINE
        assert [c.name for c in report.differential] == ["Tension headache"]

    def test_accepts_a_scalar_where_a_list_is_expected(self):
        report = DiagnosisReport.model_validate({"symptoms": "just one symptom"})
        assert report.symptoms == ["just one symptom"]

    def test_accepts_dicts_inside_string_lists(self):
        report = DiagnosisReport.model_validate(
            {"possible_causes": [{"name": "Pollen", "detail": "seasonal"}]}
        )
        assert report.possible_causes == ["Pollen - seasonal"]

    def test_accepts_a_list_where_the_diagnosis_should_be_a_string(self):
        report = DiagnosisReport.model_validate({"diagnosis": ["Flu", "Common cold"]})
        assert report.diagnosis == "Flu; Common cold"

    def test_empty_payload_yields_safe_defaults(self):
        report = DiagnosisReport.model_validate({})
        assert report.diagnosis == "Inconclusive"
        assert report.urgency is Urgency.UNKNOWN
        assert report.symptoms == []
        assert report.disclaimer

    def test_blank_strings_are_stripped_from_lists(self):
        report = DiagnosisReport.model_validate({"symptoms": ["cough", "", None, "  "]})
        assert report.symptoms == ["cough"]

    def test_round_trips_through_json(self):
        original = DiagnosisReport.model_validate({"diagnosis": "Migraine", "urgency": "urgent"})
        restored = DiagnosisReport.model_validate(original.model_dump(mode="json"))
        assert restored == original


class TestMarkdownRendering:
    def test_includes_every_populated_section(self):
        report = DiagnosisReport.model_validate(
            {
                "diagnosis": "Allergic contact dermatitis",
                "symptoms": ["Itching"],
                "possible_causes": ["New detergent"],
                "recommended_actions": ["Use an emollient"],
                "red_flags": ["Fever"],
                "follow_up_questions": ["Any new medication?"],
                "image_findings": ["Erythematous plaque"],
                "differential": [{"name": "Eczema", "confidence": 0.4}],
                "urgency": "routine",
            }
        )
        markdown = report.to_markdown()
        for expected in (
            "Allergic contact dermatitis",
            "Itching",
            "New detergent",
            "Use an emollient",
            "Fever",
            "Any new medication?",
            "Erythematous plaque",
            "Eczema",
            "40%",
        ):
            assert expected in markdown

    def test_omits_empty_sections(self):
        markdown = DiagnosisReport.model_validate({"diagnosis": "Migraine"}).to_markdown()
        assert "Possible causes" not in markdown
        assert "Red flags" not in markdown

    def test_always_carries_the_disclaimer(self):
        markdown = DiagnosisReport.model_validate({}).to_markdown()
        assert "not a medical diagnosis" in markdown.lower()

    def test_reasoning_can_be_suppressed(self):
        report = DiagnosisReport.model_validate({"reasoning": "secret chain of thought"})
        assert "secret chain of thought" in report.to_markdown()
        assert "secret chain of thought" not in report.to_markdown(include_reasoning=False)

    def test_footnote_reports_the_modalities_and_model(self):
        report = DiagnosisReport.model_validate({"diagnosis": "Migraine"})
        report.modalities_used = [Modality.TEXT, Modality.IMAGE]
        report.model = "llama-4-scout"
        report.latency_seconds = 1.5
        markdown = report.to_markdown()
        assert "text, image" in markdown
        assert "llama-4-scout" in markdown
        assert "1.50s" in markdown

    def test_transcript_is_shown_when_present(self):
        report = DiagnosisReport.model_validate({"diagnosis": "Migraine"})
        report.transcript = "my head hurts"
        assert "my head hurts" in report.to_markdown()


class TestSpeechText:
    def test_mentions_the_diagnosis_and_the_ai_caveat(self):
        report = DiagnosisReport.model_validate(
            {"diagnosis": "Migraine", "recommended_actions": ["Rest in a dark room"]}
        )
        speech = report.to_speech_text()
        assert "Migraine" in speech
        assert "Rest in a dark room" in speech
        assert "AI assistant" in speech

    def test_emergency_urgency_is_spoken(self):
        report = DiagnosisReport.model_validate(
            {"diagnosis": "Anaphylaxis", "urgency": "emergency"}
        )
        assert "immediate medical attention" in report.to_speech_text()

    def test_caps_the_spoken_action_list(self):
        report = DiagnosisReport.model_validate(
            {"diagnosis": "Flu", "recommended_actions": [f"Action {i}" for i in range(10)]}
        )
        speech = report.to_speech_text()
        assert "Action 2" in speech
        assert "Action 5" not in speech

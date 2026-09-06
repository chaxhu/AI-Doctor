"""Tests for recovering JSON from imperfect model output."""

from __future__ import annotations

import pytest

from ai_doctor.llm.json_utils import extract_json_object


class TestExtractJsonObject:
    def test_plain_json(self):
        assert extract_json_object('{"diagnosis": "Flu"}') == {"diagnosis": "Flu"}

    def test_surrounding_whitespace(self):
        assert extract_json_object('\n\n  {"a": 1}  \n') == {"a": 1}

    def test_fenced_code_block(self):
        payload = 'Here is the result:\n```json\n{"diagnosis": "Flu"}\n```\nHope that helps.'
        assert extract_json_object(payload) == {"diagnosis": "Flu"}

    def test_unlabelled_code_fence(self):
        assert extract_json_object('```\n{"a": 1}\n```') == {"a": 1}

    def test_prose_prefix_without_a_fence(self):
        payload = 'Sure! {"diagnosis": "Flu", "symptoms": ["cough"]}'
        assert extract_json_object(payload) == {"diagnosis": "Flu", "symptoms": ["cough"]}

    def test_trailing_commentary_after_the_object(self):
        payload = '{"a": 1} — let me know if you need more detail.'
        assert extract_json_object(payload) == {"a": 1}

    def test_nested_objects_are_balanced_correctly(self):
        payload = 'text {"outer": {"inner": {"deep": 1}}, "after": 2} trailing'
        assert extract_json_object(payload) == {"outer": {"inner": {"deep": 1}}, "after": 2}

    def test_braces_inside_strings_do_not_confuse_the_scanner(self):
        payload = '{"note": "use {this} carefully", "ok": true}'
        assert extract_json_object(payload) == {"note": "use {this} carefully", "ok": True}

    def test_escaped_quotes_inside_strings(self):
        payload = r'{"note": "she said \"ouch\"", "ok": true}'
        assert extract_json_object(payload)["note"] == 'she said "ouch"'

    def test_single_element_array_wrapper_is_unwrapped(self):
        assert extract_json_object('[{"diagnosis": "Flu"}]') == {"diagnosis": "Flu"}

    @pytest.mark.parametrize("payload", ["", "   ", "\n"])
    def test_empty_payload_is_rejected(self, payload):
        with pytest.raises(ValueError, match="empty"):
            extract_json_object(payload)

    @pytest.mark.parametrize(
        "payload",
        [
            "I cannot help with that request.",
            "{unbalanced: ",
            '{"a": 1',
            "[1, 2, 3]",
        ],
    )
    def test_unrecoverable_payloads_raise(self, payload):
        with pytest.raises(ValueError):
            extract_json_object(payload)

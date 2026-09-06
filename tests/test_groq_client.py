"""Tests for the Groq wrapper: retries, fallbacks and response unwrapping.

The Groq SDK is never imported here - a stub client with the same call shape is
injected instead.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_doctor.exceptions import LLMError
from ai_doctor.llm.groq_client import (
    GroqChatClient,
    _backoff_delay,
    _is_json_mode_rejection,
    _is_retryable,
)

MESSAGES = [{"role": "user", "content": "hello"}]


def _response(content):
    """Build a stub mirroring the SDK's response object."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class StubGroq:
    """Records calls and replays a scripted sequence of results."""

    def __init__(self, results):
        self._results = list(results)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class HttpError(Exception):
    """Stands in for an SDK error carrying an HTTP status code."""

    def __init__(self, status_code: int, message: str = "boom"):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture
def no_sleep(monkeypatch):
    """Make the retry backoff instant."""
    monkeypatch.setattr("ai_doctor.llm.groq_client.time.sleep", lambda _seconds: None)


class TestCompleteJson:
    def test_returns_the_parsed_object(self, settings):
        stub = StubGroq([_response('{"diagnosis": "Flu"}')])
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"diagnosis": "Flu"}

    def test_requests_json_mode_by_default(self, settings):
        stub = StubGroq([_response("{}")])
        GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")
        assert stub.calls[0]["response_format"] == {"type": "json_object"}

    def test_passes_the_configured_sampling_parameters(self, settings):
        stub = StubGroq([_response("{}")])
        GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")
        assert stub.calls[0]["temperature"] == settings.temperature
        assert stub.calls[0]["max_tokens"] == settings.max_tokens
        assert stub.calls[0]["model"] == "m"

    def test_recovers_json_wrapped_in_a_code_fence(self, settings):
        stub = StubGroq([_response('```json\n{"diagnosis": "Flu"}\n```')])
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"diagnosis": "Flu"}

    def test_unparseable_content_raises(self, settings):
        stub = StubGroq([_response("I am afraid I cannot do that.")])
        with pytest.raises(LLMError, match="Could not parse"):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")

    def test_missing_message_content_raises(self, settings):
        stub = StubGroq([_response(None)])
        with pytest.raises(LLMError, match="no message content"):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")

    def test_empty_choices_raises(self, settings):
        stub = StubGroq([SimpleNamespace(choices=[])])
        with pytest.raises(LLMError, match="no message content"):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")

    def test_joins_content_returned_as_typed_parts(self, settings):
        stub = StubGroq([_response([{"text": '{"a":'}, {"text": " 1}"}])])
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"a": 1}


class TestJsonModeFallback:
    def test_retries_without_json_mode_when_the_model_rejects_it(self, settings):
        stub = StubGroq(
            [
                HttpError(400, "response_format is not supported for this model"),
                _response('{"diagnosis": "Flu"}'),
            ]
        )
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"diagnosis": "Flu"}
        assert "response_format" in stub.calls[0]
        assert "response_format" not in stub.calls[1]

    def test_other_client_errors_are_not_retried_without_json_mode(self, settings):
        stub = StubGroq([HttpError(401, "invalid api key")])
        with pytest.raises(LLMError, match="invalid api key"):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")
        assert len(stub.calls) == 1


class TestRetries:
    def test_retries_a_rate_limit_then_succeeds(self, settings, no_sleep):
        stub = StubGroq([HttpError(429), _response('{"ok": true}')])
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"ok": True}
        assert len(stub.calls) == 2

    def test_retries_a_server_error_then_succeeds(self, settings, no_sleep):
        stub = StubGroq([HttpError(503), HttpError(502), _response('{"ok": true}')])
        client = GroqChatClient(settings, client=stub)
        assert client.complete_json(MESSAGES, model="m") == {"ok": True}
        assert len(stub.calls) == 3

    def test_gives_up_after_the_configured_number_of_attempts(self, settings, no_sleep):
        attempts = settings.max_retries + 1
        stub = StubGroq([HttpError(500) for _ in range(attempts)])
        with pytest.raises(LLMError):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")
        assert len(stub.calls) == attempts

    def test_client_errors_fail_immediately(self, settings, no_sleep):
        stub = StubGroq([HttpError(400, "bad request")])
        with pytest.raises(LLMError):
            GroqChatClient(settings, client=stub).complete_json(MESSAGES, model="m")
        assert len(stub.calls) == 1


class TestRetryClassification:
    @pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
    def test_transient_statuses_are_retryable(self, status):
        assert _is_retryable(HttpError(status))

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_client_statuses_are_not_retryable(self, status):
        assert not _is_retryable(HttpError(status))

    @pytest.mark.parametrize(
        "message", ["Connection reset", "Request timeout", "rate limit exceeded", "overloaded"]
    )
    def test_transient_messages_are_retryable_without_a_status(self, message):
        assert _is_retryable(RuntimeError(message))

    def test_an_unrecognised_error_is_not_retried(self):
        assert not _is_retryable(ValueError("something structural"))


class TestHelpers:
    @pytest.mark.parametrize(
        "message",
        [
            "response_format is unsupported",
            "json_object mode unavailable",
            "JSON mode is not supported here",
        ],
    )
    def test_detects_a_json_mode_rejection(self, message):
        assert _is_json_mode_rejection(RuntimeError(message))

    def test_ignores_unrelated_errors(self):
        assert not _is_json_mode_rejection(RuntimeError("invalid api key"))

    def test_backoff_grows_and_stays_within_the_cap(self):
        for attempt in range(1, 8):
            assert 0 < _backoff_delay(attempt) <= 8.0
        # Later attempts wait longer on average than the first.
        early = sum(_backoff_delay(1) for _ in range(50)) / 50
        late = sum(_backoff_delay(4) for _ in range(50)) / 50
        assert late > early

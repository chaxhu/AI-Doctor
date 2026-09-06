"""A small, retrying wrapper around the Groq chat-completions API.

The rest of the codebase depends on the :class:`ChatClient` protocol rather than
on Groq itself, which keeps the engine unit-testable without network access.
"""

from __future__ import annotations

import random
import time
from typing import Any, Protocol, runtime_checkable

from ai_doctor.config import Settings, get_settings
from ai_doctor.exceptions import LLMError, MissingDependencyError
from ai_doctor.llm.json_utils import extract_json_object
from ai_doctor.logging_utils import get_logger

logger = get_logger(__name__)

Message = dict[str, Any]


@runtime_checkable
class ChatClient(Protocol):
    """The narrow interface the diagnostic engine needs from an LLM backend."""

    def complete_json(self, messages: list[Message], *, model: str) -> dict[str, Any]:
        """Run a chat completion and return the parsed JSON object."""
        ...


class GroqChatClient:
    """Chat client backed by Groq Cloud.

    Args:
        settings: Configuration to use. Defaults to the process settings.
        client: A pre-built ``groq.Groq`` instance, mainly for testing.
    """

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client

    # --- Lazily constructed SDK client -------------------------------------
    @property
    def client(self) -> Any:
        """The underlying ``groq.Groq`` SDK client, created on first use."""
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise MissingDependencyError("groq", "core", "Talking to Groq Cloud") from exc

            self._client = Groq(
                api_key=self._settings.require_groq_api_key(),
                timeout=self._settings.request_timeout,
                max_retries=0,  # we run our own retry loop below
            )
        return self._client

    # --- Public API --------------------------------------------------------
    def complete_json(self, messages: list[Message], *, model: str) -> dict[str, Any]:
        """Request a JSON object from the model, retrying transient failures.

        Groq rejects ``response_format=json_object`` for some multi-modal models,
        so a rejection falls back to a plain completion whose text is then mined
        for JSON.

        Raises:
            LLMError: if every attempt fails, or the reply contains no JSON.
        """
        try:
            raw = self._complete(messages, model=model, force_json=True)
        except LLMError as exc:
            if not _is_json_mode_rejection(exc):
                raise
            logger.warning("Model %s rejected JSON mode; retrying without it.", model)
            raw = self._complete(messages, model=model, force_json=False)

        try:
            return extract_json_object(raw)
        except ValueError as exc:
            raise LLMError(str(exc)) from exc

    # --- Internals ---------------------------------------------------------
    def _complete(self, messages: list[Message], *, model: str, force_json: bool) -> str:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
        }
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        attempts = self._settings.max_retries + 1

        for attempt in range(1, attempts + 1):
            try:
                response = self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - SDK raises a wide range of errors
                last_error = exc
                if not _is_retryable(exc) or attempt == attempts:
                    raise LLMError(f"Groq request failed: {exc}") from exc
                delay = _backoff_delay(attempt)
                logger.warning(
                    "Groq request failed (attempt %d/%d): %s. Retrying in %.1fs.",
                    attempt,
                    attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            content = _first_message_content(response)
            if content is None:
                raise LLMError("Groq returned a response with no message content.")
            logger.debug("Groq responded with %d characters.", len(content))
            return content

        raise LLMError(f"Groq request failed after {attempts} attempts: {last_error}")


def _first_message_content(response: Any) -> str | None:
    """Pull ``choices[0].message.content`` out of an SDK response defensively."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    content = getattr(message, "content", None)
    if isinstance(content, list):
        # Some SDK versions return content as a list of typed parts.
        texts = [
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
            for part in content
        ]
        content = "".join(texts)
    return content if isinstance(content, str) else None


def _is_retryable(exc: Exception) -> bool:
    """Retry on rate limits, timeouts and 5xx responses; fail fast on 4xx."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status == 408 or status == 429 or status >= 500

    name = type(exc).__name__.lower()
    text = str(exc).lower()
    markers = ("timeout", "connection", "temporarily", "rate limit", "overloaded", "503", "502")
    return any(marker in name or marker in text for marker in markers)


def _is_json_mode_rejection(exc: Exception) -> bool:
    """Detect the specific 400 that means 'this model has no JSON mode'."""
    text = str(exc).lower()
    return "response_format" in text or "json_object" in text or "json mode" in text


def _backoff_delay(attempt: int, *, base: float = 0.75, cap: float = 8.0) -> float:
    """Exponential backoff with jitter, so parallel clients do not sync up."""
    return min(cap, base * (2 ** (attempt - 1))) * (0.5 + random.random() / 2)

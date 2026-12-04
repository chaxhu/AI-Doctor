"""Exception hierarchy for the AI Doctor package."""

from __future__ import annotations


class AIDoctorError(Exception):
    """Base class for every error raised by this package."""


class ConfigurationError(AIDoctorError):
    """A required setting (API key, model name, ...) is missing or invalid."""


class MissingDependencyError(AIDoctorError):
    """An optional third-party dependency is required but not installed."""

    def __init__(self, package: str, extra: str, purpose: str) -> None:
        super().__init__(
            f"{purpose} requires the '{package}' package. "
            f"Install it with: pip install 'ai-doctor[{extra}]'  (or: pip install {package})"
        )
        self.package = package
        self.extra = extra


class LLMError(AIDoctorError):
    """The inference backend failed or returned an unusable payload."""


class InvalidInputError(AIDoctorError):
    """The caller supplied no usable input, or input in an unsupported format."""


class TranscriptionError(AIDoctorError):
    """Speech-to-text failed."""


class SpeechSynthesisError(AIDoctorError):
    """Text-to-speech failed."""


class RetrievalError(AIDoctorError):
    """The RAG index is missing, inconsistent or was built with a different model."""

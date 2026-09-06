"""AI Doctor - a multi-modal (text, image, voice) medical diagnostic assistant.

The package is organised in layers:

``ai_doctor.config``      Runtime settings loaded from the environment / ``.env``.
``ai_doctor.schemas``     Typed contracts shared by every layer.
``ai_doctor.prompts``     Chain-of-thought system prompts and prompt builders.
``ai_doctor.llm``         Thin, retrying client around the Groq inference API.
``ai_doctor.modalities``  Per-modality pre-processing (text, vision, audio).
``ai_doctor.speech``      Speech-to-text and text-to-speech helpers.
``ai_doctor.core``        The orchestration engine that fuses the modalities.
``ai_doctor.api``         FastAPI service.
``ai_doctor.ui``          Gradio front end.
"""

from __future__ import annotations

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "DiagnosisReport",
    "DiagnosticEngine",
    "Settings",
    "get_settings",
]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export shim
    """Expose the headline objects without importing heavy deps at import time."""
    if name in {"Settings", "get_settings"}:
        from ai_doctor import config

        return getattr(config, name)
    if name == "DiagnosisReport":
        from ai_doctor.schemas import DiagnosisReport

        return DiagnosisReport
    if name == "DiagnosticEngine":
        from ai_doctor.core.engine import DiagnosticEngine

        return DiagnosticEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

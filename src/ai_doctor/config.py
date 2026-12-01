"""Runtime configuration.

Every tunable lives here so that the rest of the code never reads ``os.environ``
directly. Values are resolved from (in order of precedence):

1. explicit keyword arguments to :class:`Settings`,
2. environment variables (optionally prefixed with ``AI_DOCTOR_``),
3. a ``.env`` file in the project root,
4. the defaults declared below.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_doctor.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""Repository root - the directory that holds ``pyproject.toml``."""

TTSProvider = Literal["gtts", "elevenlabs"]
STTBackend = Literal["groq", "local"]


class Settings(BaseSettings):
    """Application settings, loaded once and cached by :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=(),
    )

    # --- Credentials -------------------------------------------------------
    groq_api_key: str | None = Field(
        default=None,
        description="Groq Cloud API key. Required for diagnosis and hosted transcription.",
    )
    elevenlabs_api_key: str | None = Field(
        default=None,
        description="ElevenLabs API key. Only required when tts_provider='elevenlabs'.",
    )

    # --- Models ------------------------------------------------------------
    diagnosis_model: str = Field(
        default="qwen/qwen3.8-27b",
        description="Multi-modal chat model used for diagnosis (text + vision).",
    )
    text_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Model used when the request carries no image.",
    )
    stt_model: str = Field(
        default="whisper-large-v3",
        description="Hosted speech-to-text model (used when stt_backend='groq').",
    )
    local_whisper_model: str = Field(
        default="base",
        description="openai-whisper checkpoint used when stt_backend='local'.",
    )

    # --- Behaviour ---------------------------------------------------------
    stt_backend: STTBackend = Field(
        default="groq",
        description="'groq' calls the hosted Whisper endpoint; 'local' runs openai-whisper.",
    )
    tts_provider: TTSProvider = Field(default="gtts")
    elevenlabs_voice: str = Field(default="Aria")
    elevenlabs_model: str = Field(default="eleven_turbo_v2")
    elevenlabs_output_format: str = Field(default="mp3_22050_32")

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1600, gt=0)
    request_timeout: float = Field(default=90.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)

    max_image_pixels: int = Field(
        default=1_280,
        gt=0,
        description="Longest image edge, in pixels, after downscaling before upload.",
    )
    jpeg_quality: int = Field(default=88, ge=1, le=100)

    # --- Retrieval (RAG) ---------------------------------------------------
    rag_enabled: bool = Field(
        default=False,
        description="Ground answers in retrieved MedlinePlus text. Off by default.",
    )
    rag_index_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "rag",
        description="Directory holding index.faiss, chunks.jsonl and manifest.json.",
    )
    rag_embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="sentence-transformers model used to embed chunks and queries.",
    )
    rag_top_k: int = Field(default=4, ge=1, le=20, description="Chunks retrieved per query.")
    rag_chunk_tokens: int = Field(
        default=350, ge=50, le=500, description="Maximum tokens per chunk at index time."
    )
    rag_chunk_overlap: int = Field(
        default=50, ge=0, le=200, description="Tokens repeated between neighbouring chunks."
    )

    # --- Service -----------------------------------------------------------
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, gt=0, lt=65536)
    ui_host: str = Field(default="127.0.0.1")
    ui_port: int = Field(default=7860, gt=0, lt=65536)
    ui_share: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    @field_validator("log_level")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()

    # --- Helpers -----------------------------------------------------------
    def require_groq_api_key(self) -> str:
        """Return the Groq key, or explain precisely what is missing."""
        if not self.groq_api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
                "from https://console.groq.com/keys"
            )
        return self.groq_api_key

    def require_elevenlabs_api_key(self) -> str:
        if not self.elevenlabs_api_key:
            raise ConfigurationError(
                "ELEVENLABS_API_KEY is not set but tts_provider='elevenlabs'. "
                "Set the key, or switch to the free gTTS backend with TTS_PROVIDER=gtts."
            )
        return self.elevenlabs_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the cache and re-read the environment. Useful in tests and notebooks."""
    get_settings.cache_clear()
    return get_settings()

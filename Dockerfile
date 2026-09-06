# ---------------------------------------------------------------------------
# AI Doctor - multi-modal medical diagnostic assistant.
#
#   docker build -t ai-doctor .
#   docker run --rm -p 7860:7860 --env-file .env ai-doctor          # Gradio UI
#   docker run --rm -p 8000:8000 --env-file .env ai-doctor serve    # REST API
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

# ffmpeg is needed to decode uploaded MP3/M4A voice notes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Listen on all interfaces so the ports are reachable from the host.
    UI_HOST=0.0.0.0 \
    API_HOST=0.0.0.0

WORKDIR /app

# Install dependencies first so edits to the source do not bust the layer cache.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install --upgrade pip && pip install ".[app]"

COPY assets/ ./assets/

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://localhost:${UI_PORT:-7860}/" || exit 1

ENTRYPOINT ["ai-doctor"]
CMD ["ui"]

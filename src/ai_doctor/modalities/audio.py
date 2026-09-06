"""Audio ingestion.

Normalises every audio shape the front ends produce into a file on disk that a
speech-to-text backend can read:

* a path to an existing ``.wav`` / ``.mp3`` / ``.m4a`` file,
* raw uploaded bytes,
* Gradio's ``(sample_rate, numpy_array)`` tuple from the microphone widget.

WAV encoding uses the standard library's :mod:`wave` module, so no native audio
dependency is required for the common microphone path.
"""

from __future__ import annotations

import contextlib
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ai_doctor.exceptions import InvalidInputError
from ai_doctor.logging_utils import get_logger

logger = get_logger(__name__)

AudioInput = Any
"""A path, raw bytes, or a Gradio ``(sample_rate, samples)`` tuple."""

DEFAULT_SAMPLE_RATE = 16_000


def _to_int16(samples: Any) -> Any:
    """Convert an arbitrary NumPy sample array to mono 16-bit PCM."""
    import numpy as np

    array = np.asarray(samples)
    if array.size == 0:
        raise InvalidInputError("The recording is empty - no audio was captured.")

    # Downmix any multi-channel recording to mono.
    if array.ndim > 1:
        array = array.mean(axis=tuple(range(1, array.ndim)))

    if np.issubdtype(array.dtype, np.integer):
        if array.dtype != np.int16:
            info = np.iinfo(array.dtype)
            scale = max(abs(int(info.min)), int(info.max)) or 1
            array = (array.astype(np.float64) / scale * 32767.0).clip(-32768, 32767)
        return array.astype(np.int16)

    array = array.astype(np.float64)
    peak = float(np.max(np.abs(array)))
    # Float audio is usually already in [-1, 1]; anything larger is raw PCM as float.
    if peak > 1.0:
        array = array / peak
    return (array * 32767.0).clip(-32768, 32767).astype(np.int16)


def write_wav(path: Path, samples: Any, sample_rate: int) -> Path:
    """Write mono 16-bit PCM ``samples`` to ``path`` as a RIFF/WAVE file."""
    pcm = _to_int16(samples)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate) or DEFAULT_SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    logger.debug("Wrote %d samples at %d Hz to %s.", pcm.size, sample_rate, path)
    return path


@contextlib.contextmanager
def as_audio_file(source: AudioInput, suffix: str = ".wav") -> Iterator[Path]:
    """Yield a filesystem path for ``source``, cleaning up anything temporary.

    An existing path is yielded untouched; bytes and sample arrays are written to
    a temporary file that is deleted on exit.

    Raises:
        InvalidInputError: if the payload is empty or of an unsupported type.
    """
    if source is None:
        raise InvalidInputError("No audio was supplied.")

    # 1. An already-materialised file.
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidInputError(f"Audio file not found: {path}")
        yield path
        return

    # 2. Gradio's (sample_rate, samples) microphone tuple.
    if isinstance(source, tuple) and len(source) == 2:
        sample_rate, samples = source
        temporary = Path(tempfile.mkdtemp(prefix="ai_doctor_")) / "recording.wav"
        try:
            write_wav(temporary, samples, int(sample_rate))
            yield temporary
        finally:
            _cleanup(temporary)
        return

    # 3. Raw bytes from an HTTP upload.
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise InvalidInputError("The uploaded audio file is empty.")
        temporary = Path(tempfile.mkdtemp(prefix="ai_doctor_")) / f"upload{suffix}"
        try:
            temporary.write_bytes(data)
            yield temporary
        finally:
            _cleanup(temporary)
        return

    # 4. A file-like object.
    if hasattr(source, "read"):
        with as_audio_file(source.read(), suffix=suffix) as path:
            yield path
        return

    raise InvalidInputError(f"Unsupported audio input of type {type(source).__name__}.")


def _cleanup(path: Path) -> None:
    """Remove a temporary file and its private parent directory, ignoring errors."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        path.parent.rmdir()

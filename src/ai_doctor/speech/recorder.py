"""Microphone capture for the command-line interface.

The web UI records in the browser, so this is only needed by ``ai-doctor
diagnose --record``. It depends on ``SpeechRecognition`` plus PortAudio, both of
which are optional extras.
"""

from __future__ import annotations

from pathlib import Path

from ai_doctor.exceptions import AIDoctorError, MissingDependencyError
from ai_doctor.logging_utils import get_logger

logger = get_logger(__name__)


def record_audio(
    output_path: str | Path,
    *,
    timeout: float = 20.0,
    phrase_time_limit: float | None = 30.0,
    ambient_noise_duration: float = 1.0,
) -> Path:
    """Record one utterance from the default microphone and save it as WAV.

    Recording stops when the speaker falls silent, or after
    ``phrase_time_limit`` seconds, whichever comes first.

    Args:
        output_path: Where to write the recording.
        timeout: How long to wait for speech to start before giving up.
        phrase_time_limit: Maximum length of the recorded phrase, in seconds.
        ambient_noise_duration: Seconds of room tone used to calibrate the
            silence threshold.

    Returns:
        The path that was written.

    Raises:
        MissingDependencyError: if SpeechRecognition or PyAudio is unavailable.
        AIDoctorError: if the microphone cannot be opened or nothing is captured.
    """
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise MissingDependencyError(
            "SpeechRecognition", "mic", "Recording from the microphone"
        ) from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            logger.info("Calibrating for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=ambient_noise_duration)
            logger.info("Listening - start speaking now.")
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
    except AttributeError as exc:  # PyAudio missing: sr.Microphone is undefined
        raise MissingDependencyError("pyaudio", "mic", "Recording from the microphone") from exc
    except Exception as exc:  # noqa: BLE001 - includes sr.WaitTimeoutError and OS errors
        raise AIDoctorError(f"Microphone capture failed: {exc}") from exc

    path.write_bytes(audio.get_wav_data())
    logger.info("Saved recording to %s.", path)
    return path

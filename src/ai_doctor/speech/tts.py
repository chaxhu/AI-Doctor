"""Text-to-speech: giving the doctor a voice.

Two providers:

``gtts``       Google Translate TTS - free, no key, needs a network connection.
``elevenlabs`` Higher-quality neural voices - needs ``ELEVENLABS_API_KEY``.

Both write an MP3 to disk; :func:`play_audio` handles local playback.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ai_doctor.config import Settings, TTSProvider, get_settings
from ai_doctor.exceptions import MissingDependencyError, SpeechSynthesisError
from ai_doctor.logging_utils import get_logger

logger = get_logger(__name__)

# Public ElevenLabs voices, so a friendly name in the config still works if the
# account has no custom voices to search.
_KNOWN_VOICE_IDS = {
    "aria": "9BWtsMINqrJLrRacOk9x",
    "rachel": "21m00Tcm4TlvDq8ikWAM",
    "sarah": "EXAVITQu4vr4xnSDxMaL",
    "george": "JBFqnCBsd6RMkjVDRZzb",
    "charlie": "IKne3meq5aSn9XLyUdCD",
}
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9]{20}$")


def synthesize(
    text: str,
    output_path: str | Path,
    *,
    provider: TTSProvider | None = None,
    settings: Settings | None = None,
) -> Path:
    """Render ``text`` to an MP3 at ``output_path`` and return that path.

    Raises:
        SpeechSynthesisError: if the text is empty or the provider fails.
    """
    settings = settings or get_settings()
    provider = provider or settings.tts_provider

    if not text or not text.strip():
        raise SpeechSynthesisError("Cannot synthesise speech from empty text.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if provider == "elevenlabs":
        _synthesize_elevenlabs(text, path, settings)
    else:
        _synthesize_gtts(text, path)

    logger.info("Wrote %.1f KB of speech to %s.", path.stat().st_size / 1024, path)
    return path


def _synthesize_gtts(text: str, path: Path) -> None:
    try:
        from gtts import gTTS
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError("gtts", "speech", "Text-to-speech with gTTS") from exc

    try:
        gTTS(text=text, lang="en", slow=False).save(str(path))
    except Exception as exc:  # noqa: BLE001 - gTTS surfaces network errors broadly
        raise SpeechSynthesisError(f"gTTS synthesis failed: {exc}") from exc


def _synthesize_elevenlabs(text: str, path: Path, settings: Settings) -> None:
    try:
        from elevenlabs.client import ElevenLabs
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError(
            "elevenlabs", "speech", "Text-to-speech with ElevenLabs"
        ) from exc

    client = ElevenLabs(api_key=settings.require_elevenlabs_api_key())

    try:
        audio = _elevenlabs_audio(client, text, settings)
        path.write_bytes(_collect_bytes(audio))
    except SpeechSynthesisError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SpeechSynthesisError(f"ElevenLabs synthesis failed: {exc}") from exc


def _elevenlabs_audio(client: Any, text: str, settings: Settings) -> Any:
    """Call whichever generation API this version of the SDK exposes."""
    convert = getattr(getattr(client, "text_to_speech", None), "convert", None)
    if convert is not None:
        return convert(
            voice_id=_resolve_voice_id(client, settings.elevenlabs_voice),
            model_id=settings.elevenlabs_model,
            output_format=settings.elevenlabs_output_format,
            text=text,
        )

    generate = getattr(client, "generate", None)  # SDK < 1.0
    if generate is not None:
        return generate(
            text=text,
            voice=settings.elevenlabs_voice,
            model=settings.elevenlabs_model,
            output_format=settings.elevenlabs_output_format,
        )

    raise SpeechSynthesisError(
        "This version of the elevenlabs SDK exposes neither text_to_speech.convert nor generate."
    )


def _resolve_voice_id(client: Any, voice: str) -> str:
    """Turn a voice name into a voice id, passing ids through untouched."""
    if _VOICE_ID_RE.match(voice):
        return voice

    key = voice.strip().lower()
    try:
        listing = client.voices.get_all()
        for entry in getattr(listing, "voices", []) or []:
            if str(getattr(entry, "name", "")).strip().lower() == key:
                return str(entry.voice_id)
    except Exception as exc:  # noqa: BLE001 - fall back to the static map
        logger.debug("Could not list ElevenLabs voices (%s); using the built-in map.", exc)

    if key in _KNOWN_VOICE_IDS:
        return _KNOWN_VOICE_IDS[key]

    raise SpeechSynthesisError(
        f"Unknown ElevenLabs voice {voice!r}. Set ELEVENLABS_VOICE to a voice id, "
        f"or one of: {', '.join(sorted(_KNOWN_VOICE_IDS))}."
    )


def _collect_bytes(audio: Any) -> bytes:
    """Flatten the SDK's return value - bytes or a chunk iterator - into bytes."""
    if isinstance(audio, (bytes, bytearray)):
        return bytes(audio)
    chunks = [chunk for chunk in audio if chunk]
    if not chunks:
        raise SpeechSynthesisError("The speech provider returned no audio.")
    return b"".join(chunks)


def play_audio(path: str | Path) -> None:
    """Play an audio file through the system's default output device.

    Best-effort: a missing player is logged, not raised, because playback is a
    convenience for the CLI rather than part of the diagnostic result.

    Note:
        Windows' ``Media.SoundPlayer`` only understands WAV, so the WPF
        ``MediaPlayer`` is used there instead - it handles MP3 correctly.
    """
    path = Path(path)
    if not path.is_file():
        logger.warning("Cannot play %s: file not found.", path)
        return

    command = _playback_command(path)
    if command is None:
        logger.warning("No audio player found for this platform; skipping playback of %s.", path)
        return

    try:
        subprocess.run(command, check=True, capture_output=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning("Audio playback failed: %s", exc)


def _playback_command(path: Path) -> list[str] | None:
    """Pick a playback command for the current platform, or ``None`` if there is none."""
    system = platform.system()

    if system == "Darwin":
        return ["afplay", str(path)]

    if system == "Windows":
        script = (
            "Add-Type -AssemblyName presentationCore; "
            "$p = New-Object System.Windows.Media.MediaPlayer; "
            f"$p.Open([uri]'{path.resolve()}'); $p.Play(); "
            "Start-Sleep -Milliseconds 400; "
            "while ($p.NaturalDuration.HasTimeSpan -and "
            "$p.Position -lt $p.NaturalDuration.TimeSpan) { Start-Sleep -Milliseconds 200 }; "
            "$p.Close()"
        )
        return ["powershell", "-NoProfile", "-Command", script]

    players: tuple[tuple[str, list[str]], ...] = (
        ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "quiet"]),
        ("mpg123", ["-q"]),
        ("aplay", []),
    )
    for player, args in players:
        if shutil.which(player):
            return [player, *args, str(path)]
    return None

"""Speech-to-text and text-to-speech."""

from ai_doctor.speech.stt import Transcriber, transcribe
from ai_doctor.speech.tts import play_audio, synthesize

__all__ = ["Transcriber", "transcribe", "synthesize", "play_audio"]
